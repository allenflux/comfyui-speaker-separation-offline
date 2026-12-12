"""验证 ComfyUI 注册时无需推理依赖或已安装的模型。"""
from pathlib import Path
import subprocess
import sys
import unittest


class RegistrationTests(unittest.TestCase):
    def test_node_registration_uses_only_the_standard_library(self):
        root = Path(__file__).resolve().parents[1]
        check = """
import importlib.util
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('speaker_node', root/'__init__.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
workflow = json.loads((root/'workflows/speaker_separation.api.json').read_text(encoding='utf8'))
key = workflow['1']['class_type']
assert key in module.NODE_CLASS_MAPPINGS
assert module.NODE_CLASS_MAPPINGS['SpeakerSeparationResult'].OUTPUT_NODE
assert not getattr(module.NODE_CLASS_MAPPINGS['SpeakerSeparationProcess'], 'OUTPUT_NODE', False)
assert module.NODE_CLASS_MAPPINGS[key].INPUT_TYPES()['required'].keys() == {'media_file'}
assert all(name not in sys.modules for name in ('torch', 'numpy', 'pyannote', 'onnxruntime', 'folder_paths'))
"""
        subprocess.run([sys.executable, '-I', '-S', '-c', check, str(root)], check=True)
