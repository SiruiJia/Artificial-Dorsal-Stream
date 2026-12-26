"""Synthetic EVIMO2v2 alignment, Full representation, model and checkpoint smoke."""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run


class Smoke(unittest.TestCase):
    @staticmethod
    def sequence(root,split,name):
        path=root/'samsung_mono'/'imo'/split/name
        path.mkdir(parents=True)
        times=np.arange(120,dtype=np.float64)*.001
        xy=np.tile(np.array([[7,8],[9,12],[19,24]],np.uint16),(40,1))
        pol=np.arange(120,dtype=np.uint8)%2
        np.save(path/'dataset_events_t.npy',times)
        np.save(path/'dataset_events_xy.npy',xy)
        np.save(path/'dataset_events_p.npy',pol)
        np.savez(path/'dataset_info.npz',meta={'frames':[{'id':0,'ts':.06},{'id':1,'ts':.1}]})
        mask=np.zeros((32,32),np.uint16);mask[7:15,5:13]=1000
        np.savez(path/'dataset_mask.npz',mask_0000000000=mask,mask_0000000001=mask)
    def test_all(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'dataset'
            self.sequence(root,'train','scene1_dyn_train_00_000000')
            self.sequence(root,'train','scene2_dyn_train_00_000000')
            self.sequence(root,'eval','scene3_dyn_test_00_000000')
            data=run.Sequence(next((root/'samsung_mono'/'imo'/'train').iterdir()))
            xy,p,t,mask=data.get(0,.05)
            self.assertEqual(run.CWT_SCALES,(1,2,3))
            x=run.representation(xy,p,t,*mask.shape,steps=16)
            self.assertEqual(x.shape,(8,32,32))
            self.assertTrue(np.isfinite(x).all())
            # Each pixel trajectory is independent of batch neighbors.
            seq=np.array([[0,1,0,1],[1,1,0,0]],dtype=np.float32)
            np.testing.assert_array_equal(run._trajectory(seq,.875,.293,50.)[0],
                run._trajectory(seq[:1],.875,.293,50.)[0])
            model=run.Model(pretrained=False)
            out=model(torch.randn(2,8,64,64))
            self.assertEqual(tuple(out.shape),(2,64,64))
            out.mean().backward()
            split=base/'split.json';run.make_split(root,split)
            s=json.loads(split.read_text());self.assertTrue(s['train'] and s['val'] and s['test'])
            from types import SimpleNamespace
            opts=SimpleNamespace(stride=2,dynamic_subset=True,foreground_ids=[],
                steps=16,alpha_f=.875,alpha_e=.293,ve=50.,window_ms=50.,
                width=64,height=64,polarity_invert=False)
            windows_dataset=run.Frames(root,s['train'],opts)
            payload=pickle.dumps(windows_dataset)  # Windows DataLoader uses spawn.
            self.assertLess(len(payload),20000)
            self.assertEqual(tuple(pickle.loads(payload)[0][0].shape),(8,64,64))
            cmd=[sys.executable,str(Path(run.__file__)),'train','--data',str(root),'--split',str(split),
                 '--out',str(base/'results'),'--dynamic-subset','--no-pretrained',
                 '--height','64','--width','64','--steps','16','--stride','2',
                 '--epochs','1','--batch-size','2','--workers','0','--device','cpu']
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            subprocess.run(cmd,check=True,env=env,stdout=subprocess.DEVNULL)
            for variant in ("full",):
                result=json.loads((base/'results'/variant/'test.json').read_text())
                self.assertEqual(result['test']['frames'],1)
                self.assertIn('iou',result['test'])
                ck=torch.load(base/'results'/variant/'last.pt',weights_only=False)
                self.assertFalse(ck['pending_validation'])
            subprocess.run(cmd+['--resume'],check=True,env=env,stdout=subprocess.DEVNULL)
            self.assertEqual(len(list((base/'results'/'feature_cache').glob('*.npy'))),3)

if __name__=='__main__':unittest.main()
