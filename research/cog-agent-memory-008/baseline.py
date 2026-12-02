"""Import the unchanged 006 implementation; no architecture is copied or edited."""
from pathlib import Path
import importlib
import os
import sys

BASELINE_DIR = Path(os.environ.get('COG008_BASELINE_DIR',
    str(Path(__file__).resolve().parents[1]/'cog_agent_memory_006'))).resolve()
sys.path.insert(0,str(BASELINE_DIR))

def load(name):
    module=importlib.import_module(name)
    if Path(module.__file__).resolve().parent != BASELINE_DIR:
        raise ImportError(f'{name} resolved outside the frozen 006 implementation')
    return module

models=load('models')
observations=load('observations')
training=load('train')
evaluation=load('evaluate')

