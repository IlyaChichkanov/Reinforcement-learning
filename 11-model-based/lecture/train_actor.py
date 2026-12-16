"""Запуск из 11-model-based/lecture в полной копии курса."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'10-td3/lecture'))
import td3_pendulum as td
evaluate = td.evaluate

def save_and_evaluate(actor):
    np.savez('actor.npz', **{k:v.detach().numpy() for k,v in actor.state_dict().items()})
    return evaluate(actor)

td.evaluate = save_and_evaluate
print(td.train('TD3',0)['scores'])
