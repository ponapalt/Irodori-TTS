"""The yuupro UI: request shaping, saved-data migration and the generation handlers.

The handlers run the real runtime planning and sampling on a tiny model with a dummy codec
(the pattern of ``test_inference_runtime``); only model download and loading are replaced.
"""

import tempfile
import threading
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts import tone_presets
from irodori_tts.checkpoint import InferenceDefaults
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.legacy_emoji import LEGACY_EMOJI_TAGS, convert_emoji_to_tags
from irodori_tts.tone_custom import build_custom_caption
from irodori_tts.tone_request import MAX_GENERATION_SECONDS, build_request_kwargs
from irodori_tts.yuupro_migrate import (
    SCHEMA_KEY,
    SCHEMA_VERSION,
    migrate_previous_input,
    strip_legacy_caption_prefix,
)
from tests.support import tiny_model


class EmojiConversionTests(unittest.TestCase):
    def test_emoji_becomes_a_tag_at_the_same_position(self):
        result = convert_emoji_to_tags("こんにちは😊今日は😮‍💨疲れた")
        self.assertEqual(result.text, "こんにちは[cheerful]今日は[soft exhale]疲れた")
        self.assertEqual(result.dropped, [])
        self.assertTrue(result.changed)

    def test_variation_selector_is_optional(self):
        for pause in ("⏸", "⏸️"):
            self.assertEqual(convert_emoji_to_tags(f"あ{pause}い").text, "あ[pause]い")
        for breath in ("🌬", "🌬️"):
            self.assertEqual(convert_emoji_to_tags(f"{breath}はあ").text, "[panting]はあ")

    def test_emoji_without_a_tag_is_dropped_and_reported(self):
        result = convert_emoji_to_tags("📢こんにちは📞")
        self.assertEqual(result.text, "こんにちは")
        self.assertEqual(result.dropped, ["エコー", "電話越し"])

    def test_text_without_emoji_is_untouched(self):
        for text in ("", None, "[calm]ふつうの文章。<soft>小声</soft>"):
            result = convert_emoji_to_tags(text)
            self.assertEqual(result.text, text or "")
            self.assertFalse(result.changed)

    def test_every_legacy_emoji_is_covered_with_a_tag_or_reported(self):
        for emoji, (_label, tag) in LEGACY_EMOJI_TAGS.items():
            result = convert_emoji_to_tags(emoji)
            self.assertEqual(result.text, "" if tag is None else f"[{tag}]")


class TonePresetTests(unittest.TestCase):
    def test_style_captions_do_not_carry_the_v4_reference_prefix(self):
        for preset in tone_presets.TONE_PRESETS:
            self.assertNotIn("参照音声", preset.caption, preset.id)
        self.assertNotIn("参照音声", build_custom_caption(emotion="glad").caption)

    def test_custom_caption_is_a_grammatical_sentence(self):
        self.assertEqual(
            build_custom_caption(emotion="glad", pitch=0.8).caption,
            "喜びを隠しきれないような調子で、声を高めにして話す。",
        )
        self.assertEqual(build_custom_caption().caption, "自然な口調で話す。")


class RequestKwargsTests(unittest.TestCase):
    def test_voice_caption_cannot_be_combined_with_a_speaker(self):
        with self.assertRaisesRegex(ValueError, "Voice caption"):
            build_request_kwargs(text="a", voice_caption="低い声", ref_wavs=["a.wav"])
        with self.assertRaisesRegex(ValueError, "Voice caption"):
            build_request_kwargs(
                text="a", voice_caption="低い声", ref_embed="a.speaker.safetensors"
            )
        with self.assertRaisesRegex(ValueError, "同時"):
            build_request_kwargs(text="a", ref_wavs=["a.wav"], ref_embed="a.speaker.safetensors")

    def test_blank_captions_are_unset_and_speaker_guidance_follows_the_speaker(self):
        kwargs = build_request_kwargs(text="a", voice_caption="  ", style_caption="\n")
        self.assertIsNone(kwargs["voice_caption"])
        self.assertIsNone(kwargs["style_caption"])
        self.assertEqual(kwargs["cfg_scale_speaker"], 0.0)
        kwargs = build_request_kwargs(text="a", ref_wavs=["a.wav"], speaker_kv_scale=1.5)
        self.assertEqual(kwargs["cfg_scale_speaker"], 5.0)
        self.assertEqual(kwargs["speaker_kv_scale"], 1.5)
        self.assertIsNone(build_request_kwargs(text="a", speaker_kv_scale=1.5)["speaker_kv_scale"])

    def test_length_is_bounded_by_one_generation(self):
        kwargs = build_request_kwargs(text="a", seconds=20, max_seconds=10)
        self.assertEqual((kwargs["seconds"], kwargs["max_seconds"]), (20.0, 20.0))
        with self.assertRaisesRegex(ValueError, "最大"):
            build_request_kwargs(text="a", seconds=MAX_GENERATION_SECONDS + 1)
        self.assertEqual(build_request_kwargs(text="a")["max_seconds"], MAX_GENERATION_SECONDS)


class MigrationTests(unittest.TestCase):
    OLD = {
        "m_model": "v4.1-Small（標準）",
        "dict_enabled": True,
        "b_text": "おはよう😊",
        "b_cap": "落ち着いた女性の声で話す。",
        "b_cfg_c": 4.0,
        "b_cfg_t": 3.5,
        "b_max_seconds": 120,
        "b_seconds": 90,
        "b_steps": 40,
        "v_text": "📢ねえ🤭",
        "v_cap": "参照音声の話者の声質と声色を保ったまま、明るく元気に話す。",
        "v_cfg_c": 6.0,
        "v_cfg_s": 5.0,
    }

    def test_old_input_is_carried_over_to_the_new_keys(self):
        new, notes = migrate_previous_input(self.OLD)
        self.assertEqual(new[SCHEMA_KEY], SCHEMA_VERSION)
        self.assertEqual(new["b_text"], "おはよう[cheerful]")
        self.assertEqual(new["v_text"], "ねえ[soft breathy giggle]")
        self.assertEqual(new["b_style"], "落ち着いた女性の声で話す。")
        self.assertEqual(new["v_style"], "明るく元気に話す。")
        self.assertEqual(new["b_cfg_t"], 3.5)
        self.assertEqual(new["v_cfg_style"], 6.0)
        self.assertNotIn("b_cfg_style", new)  # the old default is left to the new default
        self.assertEqual((new["b_max_seconds"], new["b_seconds"]), (60, 60))
        self.assertEqual(new["b_steps"], 40)
        for gone in ("m_model", "b_cap", "v_cap", "b_cfg_c", "v_cfg_c", "v_cfg_s"):
            self.assertNotIn(gone, new)
        self.assertTrue(notes)

    def test_migration_is_idempotent(self):
        once, _ = migrate_previous_input(self.OLD)
        twice, notes = migrate_previous_input(once)
        self.assertEqual(once, twice)
        self.assertEqual(notes, [])

    def test_meanflow_step_count_is_not_carried_over(self):
        new, _ = migrate_previous_input(
            {"m_model": "v4.1-Small-MF（高速 / MeanFlow）", "b_steps": 4}
        )
        self.assertNotIn("b_steps", new)

    def test_garbage_is_tolerated(self):
        self.assertEqual(migrate_previous_input(None)[0], {SCHEMA_KEY: SCHEMA_VERSION})
        new, _ = migrate_previous_input({"b_cfg_c": "x", "b_max_seconds": True})
        self.assertNotIn("b_cfg_style", new)

    def test_prefix_variants(self):
        for prefix in (
            "参照音声の話者の声質を保ったまま、",
            "参照音声の話者の声質と声色を保ったまま、",
            "参照音声の話者の声質をある程度保ちながら、",
        ):
            self.assertEqual(strip_legacy_caption_prefix(prefix + "静かに話す。"), "静かに話す。")


class SavedInputFileTests(unittest.TestCase):
    """The previous-input file written by v2.x is converted once and restored within ranges."""

    def setUp(self):
        import json

        from irodori_tts import yuupro_options as opts

        self.opts = opts
        self.json = json
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name, value in (
            ("SETTINGS_FILE", self.dir / "settings.json"),
            ("PREVIOUS_INPUT_FILE", self.dir / "previous.json"),
        ):
            patcher = patch.object(opts, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        opts.SETTINGS_FILE.write_text(json.dumps({"restore_input": True}), encoding="utf-8")
        opts.PREVIOUS_INPUT_FILE.write_text(
            json.dumps(MigrationTests.OLD, ensure_ascii=False), encoding="utf-8"
        )

    def test_file_is_converted_once_with_a_backup(self):
        notes = self.opts.migrate_saved_input()
        self.assertTrue(notes)
        saved = self.json.loads(self.opts.PREVIOUS_INPUT_FILE.read_text(encoding="utf-8"))
        self.assertEqual(saved[SCHEMA_KEY], SCHEMA_VERSION)
        self.assertEqual(saved["b_style"], "落ち着いた女性の声で話す。")
        backup = self.opts.PREVIOUS_INPUT_FILE.with_name("previous.json.v2.bak")
        self.assertEqual(self.json.loads(backup.read_text(encoding="utf-8")), MigrationTests.OLD)
        self.assertEqual(self.opts.migrate_saved_input(), [])

    def test_restore_clamps_numbers_and_skips_what_is_missing(self):
        self.opts.migrate_saved_input()
        ranges = {"b_seconds": (0, 60), "b_cfg_t": (0.0, 10.0)}
        updates = self.opts.restore_updates(["b_seconds", "b_cfg_t", "b_cfg_style"], ranges=ranges)
        self.assertEqual(updates[0]["value"], 60)
        self.assertEqual(updates[1]["value"], 3.5)
        self.assertNotIn("value", updates[2])


class _Tokens:
    pad_token_id = 0

    def encode(self, text):
        return torch.ones(max(1, len(text.split())), dtype=torch.long)


def _stub_runtime():
    """A runtime on a tiny model with a dummy codec; reference loading is stubbed."""
    runtime = object.__new__(InferenceRuntime)
    runtime._infer_lock = threading.RLock()
    runtime.key = RuntimeKey(checkpoint="unused", model_device="cpu", codec_device="cpu")
    runtime._active_weights = None
    runtime._host_parameters = []
    runtime.codec_device = torch.device("cpu")
    runtime._select_lora_adapter = lambda *args, **kwargs: nullcontext()
    runtime._load_speaker_embedding_condition = lambda **kwargs: (None, None)
    runtime.model = tiny_model(use_duration_predictor=True).eval()
    runtime.model_cfg = runtime.model.cfg
    runtime.model_device = torch.device("cpu")
    runtime._model_dtype = torch.float32
    runtime.train_cfg = {"sampling": {"max_clip_frames": 200, "max_prefix_frames": 7}}
    runtime.defaults = replace(
        InferenceDefaults.from_train_config(runtime.train_cfg), max_text_len=512
    )
    runtime.tokenizer = _Tokens()
    runtime.caption_tokenizer = _Tokens()
    runtime.watermarker = SimpleNamespace(ready=False)
    runtime.codec = SimpleNamespace(
        sample_rate=50,
        decode_sample_rate=50,
        decode_hop_length=2,
        model=SimpleNamespace(hop_length=2),
        decode_latent=lambda z: z[:, :, :1].transpose(1, 2).repeat_interleave(2, -1),
    )
    runtime._load_reference_latent = lambda *, batch_size, **kwargs: (
        torch.zeros(batch_size, 4, 4),
        torch.zeros(batch_size, 4, dtype=torch.bool),
    )
    return runtime


class HandlerTests(unittest.TestCase):
    """generate_clone / generate_design up to the audio files and the info text."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        import gradio_app_yuupro

        cls.app = gradio_app_yuupro

    def setUp(self):
        torch.manual_seed(17)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runtime = _stub_runtime()
        for target, value in (
            (self.app.opts, {"TEMP_DIR": Path(self.tmp.name)}),
            (self.app, {"_ensure_model": lambda progress: self.runtime}),
        ):
            for name, new in value.items():
                patcher = patch.object(target, name, new)
                patcher.start()
                self.addCleanup(patcher.stop)

    def _clone(self, **overrides):
        args = {
            "text": "hello world",
            "style_caption": "calm",
            "ref_audio": None,
            "extra_refs": None,
            "speaker_embed_file": None,
            "speaker_embed_path_text": "",
            "num_steps": 1,
            "cfg_t": 3.0,
            "cfg_s": 5.0,
            "cfg_style": 5.0,
            "cfg_tag": 5.0,
            "seed_raw": "3",
            "speed": 1.0,
            "dict_text": "",
            "dict_enabled": True,
            "save_audio": False,
            "num_candidates": 1,
            "max_seconds": 60,
            "specified_seconds": 0,
            "dur_scale": 1.0,
            "t_schedule_mode": "linear",
            "sway_coeff": -1.0,
            "speaker_kv_scale": 1.0,
            "lora_adapter_raw": "",
        }
        args.update(overrides)
        return self.app.generate_clone(**args)

    def _design(self, **overrides):
        args = {
            "text": "hello world",
            "voice_caption": "low voice",
            "style_caption": "calm",
            "num_steps": 1,
            "cfg_t": 3.0,
            "cfg_voice": 3.0,
            "cfg_style": 5.0,
            "cfg_tag": 5.0,
            "seed_raw": "3",
            "speed": 1.0,
            "dict_text": "",
            "dict_enabled": True,
            "save_audio": False,
            "num_candidates": 1,
            "t_schedule_mode": "linear",
            "sway_coeff": -1.0,
        }
        args.update(overrides)
        return self.app.generate_design(**args)

    def test_clone_without_reference_with_style_caption(self):
        audio, _cand, paths, _dl, info = self._clone()
        self.assertTrue(Path(audio).is_file())
        self.assertEqual(paths, [audio])
        self.assertIn("Seed: 3", info)
        self.assertIn("スタイル説明文あり", info)

    def test_clone_with_reference_audio_and_candidates(self):
        wav = Path(self.tmp.name) / "ref.wav"
        wav.write_bytes(b"")
        _audio, _cand, paths, _dl, info = self._clone(
            ref_audio=str(wav), num_candidates=2, speaker_kv_scale=1.5
        )
        self.assertEqual(len(paths), 2)
        self.assertIn("参照あり", info)
        self.assertIn("候補: 2本", info)

    def test_design_with_voice_and_style_captions(self):
        audio, _cand, paths, _dl, info = self._design()
        self.assertTrue(Path(audio).is_file())
        self.assertIn("声の説明文あり/スタイル説明文あり", info)

    def test_design_without_any_caption_is_allowed(self):
        _audio, _cand, _paths, _dl, info = self._design(voice_caption="", style_caption="")
        self.assertIn("声の指定なし/スタイル説明文なし", info)

    def test_legacy_emoji_in_the_text_is_converted_and_reported(self):
        *_, info = self._design(text="hello 😊 world")
        self.assertIn("😊→[cheerful]", info)

    def test_dictionary_is_applied_before_generation(self):
        *_, info = self._clone(dict_text="hello=konnichiwa")
        self.assertIn("辞書適用後: konnichiwa world", info)

    def test_dictionary_preview_shows_what_will_be_read(self):
        shown = self.app.preview_dict("hello 😊", "hello=konnichiwa", True)
        self.assertEqual(shown["value"], "konnichiwa [cheerful]")

    def test_runtime_key_accepts_the_fields_the_app_sets(self):
        key = self.app._make_key("dummy.safetensors", self.app._resolve_precision())
        self.assertEqual(key.codec_repo, self.app.CODEC_REPO)
        self.assertEqual(key.model_precision, "fp32")

    def test_voice_caption_with_a_reference_is_rejected_in_japanese(self):
        import gradio as gr

        with self.assertRaises(gr.Error) as caught:
            self.app._synthesize(None, text="a", voice_caption="x", ref_wavs=["a.wav"])
        self.assertIn("Voice caption", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
