"""Offline checks for private HF upload routing; no network or training."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from mjlab_microduck.checkpoint_upload import PrivateCheckpointUploader
from mjlab.tasks.registry import load_rl_cfg


class FakeHub:
    def __init__(self, private=True):
        self.private=private; self.commits=[]; self.fail=False
    def model_info(self, repo):return SimpleNamespace(private=self.private)
    def auth_check(self,repo,**kw):return None
    def create_commit(self, **kw):
        if self.fail:raise ConnectionError('simulated offline')
        self.commits.append({op.path_in_repo:Path(op.path_or_fileobj).read_bytes() for op in kw['operations']})


class PrivateUploadChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)/'xgoduck_sitstand'/'run';self.run.mkdir(parents=True)
        self.checkpoint=self.run/'model_0.pt';self.checkpoint.write_bytes(b'checkpoint 0')
        self.hub=FakeHub()
    def uploader(self):return PrivateCheckpointUploader('arriettyc/microduck',self.run,api=self.hub)
    def test_sitstand_routing_including_runtimehome(self):
        for task in ('Mjlab-SitStand-Flat-XgoDuck','Mjlab-SitStand-Rough-XgoDuck','Mjlab-SitStand-Flat-XgoDuck-RuntimeHome'):
            cfg=load_rl_cfg(task)
            self.assertEqual(cfg.logger,'wandb');self.assertEqual(cfg.hf_model_repo,'arriettyc/microduck')
            self.assertFalse(cfg.upload_model)  # W&B model files off; HF path on.
            self.assertEqual(cfg.save_interval,250)
    def test_public_repo_rejected_before_commit(self):
        self.hub.private=False
        with self.assertRaises(ValueError):self.uploader()
        self.assertFalse(self.hub.commits)
    def test_visibility_rechecked_and_pending_retained(self):
        uploader=self.uploader();self.hub.private=False
        self.assertFalse(uploader.save(self.checkpoint,0))
        self.assertFalse(self.hub.commits)
        self.assertEqual(len(list(uploader.queue.glob('*/upload.json'))),1)
    def test_failed_upload_retries_immutable_snapshot(self):
        uploader=self.uploader();self.hub.fail=True
        self.assertFalse(uploader.save(self.checkpoint,0))
        self.checkpoint.write_bytes(b'changed local file')
        self.hub.fail=False;self.assertTrue(uploader.retry_pending())
        self.assertEqual(next(iter(self.hub.commits[0].values())),b'checkpoint 0')
        self.assertFalse(list(uploader.queue.glob('*/upload.json')))
    def test_whitelist_and_versioned_matching_export(self):
        uploader=self.uploader();onnx=self.run/'run.onnx';onnx.write_bytes(b'onnx 0')
        (self.run/'my_notes.md').write_text('PRIVATE NOTES')
        params=self.run/'params';params.mkdir();(params/'agent.yaml').write_text('logger: wandb')
        (params/'private.txt').write_text('DO NOT UPLOAD')
        self.assertTrue(uploader.save(self.checkpoint,0,onnx=onnx,normalization={'actor':{'until':0}}))
        payload=self.hub.commits[0];prefix='runs/xgoduck_sitstand/run/'
        self.assertEqual(set(payload),{prefix+'model_0.pt',prefix+'model_0.onnx',prefix+'model_0.json',prefix+'params/agent.yaml'})
        self.assertEqual(json.loads(payload[prefix+'model_0.json'])['normalization']['actor']['until'],0)
    def test_no_fresh_export_means_no_onnx_upload(self):
        (self.run/'run.onnx').write_bytes(b'old export')
        self.assertTrue(self.uploader().save(self.checkpoint,0))
        self.assertFalse(any(k.endswith('.onnx') for k in self.hub.commits[0]))
    def runner(self):
        runner=MicroduckOnPolicyRunner.__new__(MicroduckOnPolicyRunner)
        runner._hf_checkpoints=self.uploader()
        runner.current_learning_iteration=0
        runner.alg=SimpleNamespace(actor=SimpleNamespace(obs_normalizer=SimpleNamespace(until=0)),
                                   critic=SimpleNamespace(obs_normalizer=SimpleNamespace(until=None)))
        return runner
    def test_runner_save_uploads_fresh_export(self):
        runner=self.runner()
        def parent_save(_runner,path,infos=None):
            Path(path).write_bytes(b'saved actor critic optimizer')
            import onnx
            h=onnx.helper
            model=h.make_model(h.make_graph([h.make_node('Identity',['x'],['y'])],'test',
                [h.make_tensor_value_info('x',onnx.TensorProto.FLOAT,[1])],
                [h.make_tensor_value_info('y',onnx.TensorProto.FLOAT,[1])]))
            onnx.save(model,self.run/'run.onnx')
        with patch.object(VelocityOnPolicyRunner,'save',parent_save):runner.save(str(self.checkpoint))
        payload=self.hub.commits[0]
        self.assertEqual(payload['runs/xgoduck_sitstand/run/model_0.onnx'],(self.run/'run.onnx').read_bytes())
        meta=json.loads(payload['runs/xgoduck_sitstand/run/model_0.json'])
        self.assertEqual(meta['normalization']['actor']['until'],0)
    def test_runner_export_failure_skips_stale_export(self):
        runner=self.runner();(self.run/'run.onnx').write_bytes(b'old export')
        def parent_save(_runner,path,infos=None):Path(path).write_bytes(b'new checkpoint')
        with patch.object(VelocityOnPolicyRunner,'save',parent_save):runner.save(str(self.checkpoint))
        self.assertFalse(any(name.endswith('.onnx') for name in self.hub.commits[0]))
    def test_runner_incomplete_new_export_skipped(self):
        runner=self.runner()
        def parent_save(_runner,path,infos=None):
            Path(path).write_bytes(b'new checkpoint')
            (self.run/'run.onnx').write_bytes(b'incomplete export')
        with patch.object(VelocityOnPolicyRunner,'save',parent_save):runner.save(str(self.checkpoint))
        self.assertFalse(any(name.endswith('.onnx') for name in self.hub.commits[0]))
    def test_modified_pending_snapshot_rejected(self):
        uploader=self.uploader();self.hub.fail=True;uploader.save(self.checkpoint,0)
        staged=next(uploader.queue.glob('*/model_0.pt'));staged.write_bytes(b'corrupted')
        self.hub.fail=False;self.assertFalse(uploader.retry_pending());self.assertFalse(self.hub.commits)


if __name__=='__main__':unittest.main(verbosity=2)
