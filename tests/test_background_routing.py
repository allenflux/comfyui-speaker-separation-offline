"""验证音乐路由与故障降级，不把模拟结果视作分离音质验证。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'speaker_runtime'))
from background_routing import prepare_background, run_worker
from preprocess_background import decide_music, verify_assets
from prepare_background_assets import prepare_assets


class BackgroundRoutingTests(unittest.TestCase):
    def test_detection_rules(self):
        self.assertEqual(decide_music([0.01]*100)['decision'], 'bypass')
        self.assertEqual(decide_music([0.1]*30+[0.9]*5+[0.1]*65)['decision'], 'music_detected')
        self.assertEqual(decide_music([0.1]*30+[0.9]+[0.1]*69)['decision'], 'bypass')
        with self.assertRaises(ValueError):
            decide_music([float('nan')])

    def test_missing_environment_preserves_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root/'original.wav'
            original.write_bytes(b'original audio')
            destination = root/'input.wav'
            report = prepare_background(root, original, original, destination)
            self.assertEqual(destination.read_bytes(), original.read_bytes())
            self.assertEqual(report['status'], 'degraded')

    def test_failed_worker_replaces_partial_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root/'original.wav'
            original.write_bytes(b'original audio')
            destination = root/'input.wav'
            destination.write_bytes(b'partial output')
            executable = root/'.background-venv'/('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
            executable.parent.mkdir(parents=True)
            executable.touch()
            with patch('background_routing.run_worker', side_effect=subprocess.TimeoutExpired('worker', 3600)):
                report = prepare_background(root, original, original, destination)
            self.assertEqual(destination.read_bytes(), original.read_bytes())
            self.assertEqual(report['route'], 'original')
            self.assertEqual(json.loads((root/'background.json').read_text())['status'], 'degraded')

    def test_successful_worker_routes(self):
        for route in ('original', 'mel_band_vocals'):
            with self.subTest(route=route), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                original, destination = root/'original.wav', root/'input.wav'
                original.write_bytes(b'original audio')
                executable = root/'.background-venv'/('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
                executable.parent.mkdir(parents=True)
                executable.touch()

                def worker(*args, **kwargs):
                    if route == 'mel_band_vocals':
                        destination.write_bytes(b'extracted vocals')
                    (root/'background.json').write_text(json.dumps({'status': 'completed', 'route': route}))

                with patch('background_routing.run_worker', side_effect=worker):
                    report = prepare_background(root, original, original, destination)
                self.assertEqual(report['route'], route)
                self.assertEqual(destination.read_bytes(), b'original audio' if route == 'original' else b'extracted vocals')

    def test_model_integrity_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'yamnet.onnx').write_bytes(b'corrupted model')
            with self.assertRaises(ValueError):
                verify_assets(root, 'yamnet')
            with self.assertRaises(ValueError):
                prepare_assets(root, check=True)
            self.assertEqual((root/'yamnet.onnx').read_bytes(), b'corrupted model')

    def test_assets_check_does_not_create_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'missing'
            with self.assertRaises(FileNotFoundError):
                prepare_assets(root, check=True)
            self.assertFalse(root.exists())

    def test_real_worker_timeout(self):
        with tempfile.TemporaryDirectory() as temp:
            with (Path(temp)/'worker.log').open('w') as log:
                with self.assertRaises(subprocess.TimeoutExpired):
                    run_worker([sys.executable, '-c', 'import time; time.sleep(5)'],
                               Path(temp), log, timeout_seconds=0.1)


if __name__ == '__main__':
    unittest.main()
