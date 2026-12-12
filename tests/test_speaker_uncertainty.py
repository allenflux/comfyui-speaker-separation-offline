"""通用的人数冲突、局部漏音及待归属输出契约；不使用业务样本时间点。"""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'speaker_runtime'))
from speaker_decisions import choose_local_count
from audit_track_coverage import audit_coverage


class CountDecisionTests(unittest.TestCase):
    def test_confident_model_is_not_overridden_by_time_table(self):
        selected, report = choose_local_count([8, 1, -3], [1, 2, 3], 2)
        self.assertEqual(selected, 1)
        self.assertEqual(report['count_policy'], 'count_conflict_preserve_selector')

    def test_time_table_can_resolve_close_alternative(self):
        self.assertEqual(choose_local_count([1, 0.7, -3], [1, 2, 3], 2)[0], 2)

    def test_no_automatic_downward_override(self):
        self.assertEqual(choose_local_count([-2, -1, 5], [1, 2, 3], 1)[0], 3)

    def test_count_validation(self):
        for scores, counts, floor in [([float('nan')], [1], 1), ([1, 2], [1], 1), ([1], [1], 4)]:
            with self.assertRaises(ValueError):
                choose_local_count(scores, counts, floor)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.rate = 16000
        t = np.arange(self.rate*4)/self.rate
        self.a = 0.1*np.sin(2*np.pi*233*t)
        self.b = 0.08*np.sin(2*np.pi*377*t)

    def test_correct_single_and_overlapping_tracks_are_unchanged(self):
        for original, tracks in [(self.a, self.a[None]), (self.a+self.b, np.stack([self.a, self.b]))]:
            before = tracks.copy()
            unresolved, report = audit_coverage(original, tracks, self.rate)
            self.assertFalse(report['intervals'])
            np.testing.assert_array_equal(unresolved, 0)
            np.testing.assert_array_equal(tracks, before)

    def test_gaps_at_different_positions_are_preserved_without_inventing_identity(self):
        for seconds in (0.25, 1.17, 2.63):
            with self.subTest(seconds=seconds):
                tracks = self.a[None].copy()
                start, end = round(seconds*self.rate), round((seconds+0.25)*self.rate)
                tracks[:, start:end] *= 0.05
                unresolved, report = audit_coverage(self.a, tracks, self.rate)
                self.assertEqual(report['status'], 'needs_review')
                core = slice(start+400, end-400)
                np.testing.assert_allclose((tracks.sum(0)+unresolved)[core], self.a[core], atol=1e-7)
                self.assertNotIn('speaker', report['intervals'][0])

    def test_missing_one_of_two_sources_is_caught_without_large_energy_drop(self):
        unresolved, report = audit_coverage(self.a+self.b, self.a[None], self.rate)
        self.assertTrue(report['intervals'])
        np.testing.assert_allclose(unresolved[1000:-1000], self.b[1000:-1000], atol=1e-7)

    def test_coherent_attenuation_beyond_three_db_is_caught(self):
        for gain in (0.5, 0.6, 0.7):
            with self.subTest(gain=gain):
                tracks = self.a[None]*gain
                unresolved, report = audit_coverage(self.a, tracks, self.rate)
                self.assertTrue(report['intervals'])
                np.testing.assert_allclose((tracks.sum(0)+unresolved)[1000:-1000], self.a[1000:-1000], atol=1e-7)

    def test_silence_and_tiny_noise_do_not_create_review_tracks(self):
        for wave in (np.zeros_like(self.a), self.a*0.0001):
            unresolved, report = audit_coverage(wave, np.zeros((1, len(wave))), self.rate)
            self.assertFalse(report['intervals'])
            self.assertFalse(np.any(unresolved))

    def test_gain_overshoot_does_not_create_negative_speech_recovery(self):
        unresolved, report = audit_coverage(self.a, self.a[None]*2, self.rate)
        self.assertFalse(report['intervals'])
        self.assertFalse(np.any(unresolved))

    def test_invalid_audio_is_rejected(self):
        with self.assertRaises(ValueError):
            audit_coverage(self.a, np.zeros((1, 10)), self.rate)
        bad = self.a.copy()
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            audit_coverage(bad, self.a[None], self.rate)


class NodeUncertaintyTests(unittest.TestCase):
    def test_unknown_audio_is_available_but_not_a_speaker(self):
        package = types.ModuleType('_speaker_contract_test')
        package.__path__ = [str(ROOT)]
        folders = types.ModuleType('folder_paths')
        torch = types.ModuleType('torch')

        class Tensor:
            def unsqueeze(self, axis):
                return self

        torch.from_numpy = lambda wave: Tensor()
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {
                '_speaker_contract_test': package, 'folder_paths': folders, 'torch': torch}):
            directory = Path(temp)
            folders.get_input_directory = lambda: str(directory)
            folders.get_output_directory = lambda: str(directory/'output')
            (directory/'source.wav').touch()
            nodes = importlib.import_module('_speaker_contract_test.nodes_separation')

            def fake_separation(source, output):
                output.mkdir(parents=True)
                wave = np.sin(np.arange(16000)*0.1).astype('float32')*0.1
                sf.write(output/'person.wav', wave, 16000, subtype='FLOAT')
                sf.write(output/'unknown.wav', wave*0.5, 16000, subtype='FLOAT')
                return {'status': 'completed_unverified', 'quality_status': 'needs_review',
                        'sample_rate': 16000, 'seconds': 1, 'requires_review': True,
                        'speaker_tracks': [{'speaker': 'SPEAKER_00', 'file': str(output/'person.wav'), 'samples': 16000}],
                        'unresolved_audio': {'file': str(output/'unknown.wav'), 'samples': 16000,
                                             'kind': 'unresolved_not_a_speaker'}}

            with patch.object(nodes, 'run_separation', side_effect=fake_separation):
                result = nodes.AutomaticSpeakerSeparation().run('source.wav')
            self.assertEqual(len(result['result'][0]), 1)
            self.assertEqual(result['result'][1], ['SPEAKER_00'])
            payload = json.loads(result['result'][2])
            self.assertTrue(payload['requires_review'])
            self.assertEqual(payload['unresolved_audio']['kind'], 'unresolved_not_a_speaker')
            self.assertEqual(len(result['ui']['audio']), 2)
            self.assertEqual(result['ui']['audio'][-1]['filename'], 'unresolved_audio.wav')


if __name__ == '__main__':
    unittest.main()
