"""The primary workflow never needs a saved topic, reference recording or vendor key."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from openmic import cli, dylan
from openmic.models import AgentMessage, WorkflowResult


def new_work(topic):
    writer = f"[SETUP]我给{topic}起了个名，叫室友。\n[PUNCHLINE]结果它还真学会了，不干活。"
    marked = writer.replace("[PUNCHLINE]", "[PAUSE=0.64]\n[PUNCHLINE][EMOTION=surprised]")
    marked = marked.replace("不干活", "[EMPHASIS]不干活[/EMPHASIS]")
    messages = [
        AgentMessage("JokeWriter", "这段已经返工"),
        AgentMessage("PerformanceCoach", "<SCRIPT>旧稿</SCRIPT>"),
        AgentMessage("JokeWriter", writer),
        AgentMessage("PerformanceCoach", "<SCRIPT>" + marked + "</SCRIPT>"),
        AgentMessage("QualityController", "DECISION: APPROVED"),
    ]
    return WorkflowResult(True, 8, messages, 1, adaptation_source_id="fixture")


class DylanTests(unittest.TestCase):
    def test_new_coach_script_not_a_saved_topic(self):
        for topic in ["扫地机器人", "新买的洗衣机", "阳台上那台烘干机"]:
            result = new_work(topic)
            body = dylan.script_from_result(result)
            with patch("openmic.dylan._engine") as factory:
                engine = factory.return_value
                engine.perform.return_value = (b"fixture", {"seconds": 9.0, "review": []}, "字幕")
                audio, report, _ = dylan.synthesize(body, source_id=result.adaptation_source_id)
            passed = engine.perform.call_args.args[0]["jobs"]
            self.assertEqual(len(passed), 2)
            self.assertIn(topic, passed[0]["text"])
            self.assertEqual(passed[1]["text"], "结果它还真学会了，不干活。")
            self.assertEqual(passed[1]["instruct"], dylan.STYLE + "带一点意外。")
            self.assertEqual(passed[1]["emphasis"], ["不干活"])
            self.assertEqual(passed[1]["gap"], 0.64)
            self.assertEqual([j["requested_speed"] for j in passed], [1.05, 0.95])
            self.assertEqual((audio.voice, audio.sample_rate), ("Dylan", 16000))
            self.assertEqual(report["adaptation_source_id"], "fixture")

    def test_cli_handoff(self):
        with tempfile.TemporaryDirectory() as tmp, patch("openmic.dylan._engine") as factory:
            wav = Path(tmp) / "test.wav"
            engine = factory.return_value
            engine.perform.return_value = (b"fixture", {"seconds": 1.0, "review": []}, "字幕")
            with redirect_stdout(io.StringIO()):
                cli.main(["--topic", "去公园喂松鼠", "--backend", "mock", "--wav", str(wav)])
            self.assertIn("喂松鼠", engine.perform.call_args.args[0]["jobs"][0]["text"])
            self.assertNotIn("表演标记", str(engine.perform.call_args))
            self.assertEqual(wav.read_bytes(), b"fixture")
            self.assertEqual(wav.with_suffix(".srt").read_text("utf8"), "字幕")
            self.assertEqual(json.loads(wav.with_suffix(".json").read_bytes())["review"], [])

    def test_quality_and_text_lock(self):
        result = new_work("音箱")
        for change in [
            dict(approved=False),
            dict(validation_issues=("review",)),
            dict(messages=result.messages[:-2]),
            dict(
                messages=result.messages[:3]
                + [AgentMessage("PerformanceCoach", "<SCRIPT>换稿</SCRIPT>")]
            ),
        ]:
            with self.assertRaises(ValueError):
                dylan.script_from_result(replace(result, **change))

    def test_turns_and_exact_emphasis(self):
        script = (
            "[INTRO]我说了两次。可是我只想强调一次。\n"
            "[SETUP]一次是一次，[EMPHASIS]一次[/EMPHASIS]是两次。\n"
            "[PUNCHLINE]我又说了一遍。\n[PAUSE=2.0]\n"
            "[SETUP]你数清了吗？\n[PAUSE=0]\n[CALLBACK]我没有。"
        )
        result = dylan.plan(script)
        jobs = result["jobs"]
        self.assertEqual([j["gap"] for j in jobs], [0.23, 0.42, 0.42, 0.8, 1.1, 0])
        self.assertEqual(jobs[2]["spans"], [[6, 8]])
        self.assertEqual(result["tail"], 2.0)

    def test_missing_or_bad_model_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                dylan.check_model(root)
            folder = Path(root) / "models/dylan"
            folder.mkdir(parents=True)
            (folder / "model.safetensors").write_bytes(b"wrong")
            (folder / "manifest9.json").write_text(
                json.dumps({"arm": "dylan", "assembled": dylan.MODEL_SHA})
            )
            with self.assertRaises(ValueError):
                dylan.check_model(root)

    def test_reference_plans(self):
        directory = Path(__file__).resolve().parents[1] / "examples/jyb_run_02"
        jobs = [
            job
            for p in directory.glob("*.txt")
            for job in dylan.plan(p.read_text(encoding="utf-8-sig"))["jobs"]
        ]
        self.assertEqual(len(jobs), 166)
        self.assertEqual(sum(len(j["spans"]) for j in jobs), 54)
        self.assertEqual(sum(j["gap"] == 1.1 for j in jobs), 42)
        self.assertEqual(sum(j["gap"] == 0.8 for j in jobs), 42)


class DylanAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from openmic import dylan_audio
        except ModuleNotFoundError as exc:
            if exc.name not in {
                "pypinyin",
                "pyloudnorm",
                "scipy",
                "soundfile",
                "numpy",
                "imageio_ffmpeg",
            }:
                raise
            raise unittest.SkipTest("install tools/dylan/requirements.txt for renderer tests")
        cls.renderer = dylan_audio

    def test_numeric_omission_is_flagged(self):
        result = self.renderer.content("我点了3份。", "我点了份", "我点了份")
        self.assertFalse(result["exact"] or result["phonetic"])

    def test_real_qwen_call_arguments_with_new_text(self):
        from unittest.mock import Mock
        import numpy as np

        body = dylan.script_from_result(new_work("会打嗝的打印机"))
        jobs = dylan.plan(body)["jobs"]
        engine = self.renderer.Engine.__new__(self.renderer.Engine)
        engine.net = Mock()
        engine.net.generate_custom_voice.return_value = ([np.ones(2400)] * 2, 24000)
        with patch.dict("sys.modules", {"torch": Mock()}), patch("numpy.random.seed"):
            from contextlib import nullcontext
            import sys

            sys.modules["torch"].inference_mode.return_value = nullcontext()
            clips = list(engine.generate(jobs, 77))
        args = engine.net.generate_custom_voice.call_args.kwargs
        self.assertEqual(args["speaker"], "Dylan")
        self.assertIn("会打嗝的打印机", args["text"][0])
        self.assertEqual(args["instruct"], [q["instruct"] for q in jobs])
        self.assertEqual([clip[:4] for clip in clips], [b"fLaC"] * 2)

    def test_only_retry_unaccepted_sentences(self):
        from types import SimpleNamespace

        jobs = dylan.plan(dylan.script_from_result(new_work("门铃")))
        requested = []

        def generate(batch, seed):
            requested.append([j["key"] for j in batch])
            return [None] * len(batch)

        def check(q, raw, name, seed):
            return {"ok": q["key"] == "s00" or name == "retry1"}, None

        engine = self.renderer.Engine.__new__(self.renderer.Engine)
        engine.generate = generate
        engine.checks = SimpleNamespace(process=check, source=dylan.MODEL_SHA)
        with patch("openmic.dylan_audio.assemble") as join:
            engine.perform(jobs)
        self.assertEqual(requested, [["s00", "s01"], ["s01"], ["s01"]])
        self.assertEqual(join.call_args.args[2], dylan.MODEL_SHA)


class DylanWorkflowTests(unittest.TestCase):
    def test_fresh_autogen_result_to_wav(self):
        topic = "共享充电宝"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("openmic.cli.AutoGenConfig.from_env"),
            patch("openmic.cli.AutoGenV02Workflow") as workflow,
            patch("openmic.dylan._engine") as factory,
        ):
            workflow.return_value.run.return_value = new_work(topic)
            engine = factory.return_value
            engine.perform.return_value = (b"audio", {"seconds": 3.0, "review": []}, "字幕")
            path = Path(tmp) / "live.wav"
            with redirect_stdout(io.StringIO()):
                cli.main(
                    [
                        "--topic",
                        topic,
                        "--backend",
                        "autogen",
                        "--content-mode",
                        "cfunset",
                        "--wav",
                        str(path),
                    ]
                )
            self.assertEqual(workflow.return_value.run.call_args.args[0].topic, topic)
            self.assertEqual(workflow.call_args.kwargs["content_mode"], "cfunset")
            self.assertIn(topic, engine.perform.call_args.args[0]["jobs"][0]["text"])
            self.assertEqual(
                json.loads(path.with_suffix(".json").read_bytes())["adaptation_source_id"],
                "fixture",
            )

    def test_editor_drops_previous_audio(self):
        from streamlit.testing.v1 import AppTest
        from openmic.tts import TTSResult

        page = Path(__file__).resolve().parents[1] / "src/openmic/streamlit_app.py"
        meta = TTSResult(b"audio", "audio/wav", "OpenMic SFT", "Dylan", 16000, 1, 3.0, 2.0)
        with patch(
            "openmic.dylan.synthesize", return_value=(meta, {"review": []}, "字幕")
        ) as render:
            app = AppTest.from_file(str(page)).run(timeout=10)
            app.radio[0].set_value("mock")
            app.button[0].click().run(timeout=10)
            fresh = "[SETUP]昨天我买了本菜谱。\n[PUNCHLINE]现在它是外卖的杯垫。"
            app.text_area[1].set_value(fresh).run(timeout=10)
            next(button for button in app.button if button.label == "生成 16 kHz WAV").click().run(
                timeout=10
            )
            self.assertFalse(app.exception)
            self.assertEqual(render.call_args.args[0], fresh)
            self.assertEqual(app.session_state["audio"], b"audio")
            app.text_area[1].set_value(fresh + "我还留了小票。").run(timeout=10)
            self.assertFalse(app.exception)
            self.assertNotIn("audio", app.session_state)
