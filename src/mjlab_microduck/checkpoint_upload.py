"""Private Hugging Face checkpoint uploads, independent of W&B metrics.

Only explicitly staged checkpoint/export/config files are uploaded. Failed
snapshots stay local and are retried on the next save or explicit retry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import CommitOperationAdd, HfApi, get_token
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import validate_repo_id


class PrivateCheckpointUploader:
    def __init__(self, repo_id: str, run_dir: Path, *, api=None):
        validate_repo_id(repo_id)
        self.repo_id = repo_id
        self.run_dir = Path(run_dir).resolve()
        self.prefix = f"runs/{self.run_dir.parent.name}/{self.run_dir.name}"
        self.queue = self.run_dir/".hf_upload_queue"
        if api is None:
            if get_token() is None:
                raise RuntimeError("HF checkpoint upload requires login: run `.venv/bin/hf auth login` before training. No token is stored in training config.")
            api = HfApi()
        self.api = api
        try:
            self._require_private()
        except RepositoryNotFoundError:
            # Creation is private; an existing public repo is never converted.
            self.api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
            self._require_private()
        self.api.auth_check(repo_id, repo_type="model", write=True)

    def _require_private(self):
        info = self.api.model_info(self.repo_id)
        if info.private is not True:
            raise ValueError(f"Refusing checkpoint upload: {self.repo_id} is not a private HF model repository")

    def save(self, checkpoint: Path, iteration: int, *, onnx: Path | None = None,
             normalization=None):
        """Snapshot only this save's files before touching the network."""
        checkpoint = Path(checkpoint).resolve()
        if checkpoint.parent != self.run_dir or checkpoint.suffix != ".pt":
            raise ValueError("Expected a checkpoint in this run directory")
        self.queue.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f"model_{iteration}_", dir=self.queue))
        manifest = {"schema":1, "repo_id":self.repo_id, "prefix":self.prefix,
                    "iteration":int(iteration), "normalization":normalization or {},
                    "files":{}}
        sources = [(checkpoint, checkpoint.name)]
        if onnx is not None:
            onnx = Path(onnx).resolve()
            if onnx.parent != self.run_dir or onnx.suffix != ".onnx":
                raise ValueError("Expected this run's fresh ONNX export")
            sources.append((onnx, checkpoint.stem+".onnx"))
        for name in ("env.yaml", "agent.yaml"):
            path = self.run_dir/"params"/name
            if path.is_file():sources.append((path, "params/"+name))
        for source, relative in sources:
            target = stage/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            manifest["files"][relative] = hashlib.sha256(target.read_bytes()).hexdigest()
        metadata_name = checkpoint.stem+".json"
        metadata = {k:v for k,v in manifest.items() if k != "prefix"}
        (stage/metadata_name).write_text(json.dumps(metadata, indent=2)+"\n")
        manifest["metadata_file"] = metadata_name
        (stage/"upload.json").write_text(json.dumps(manifest, indent=2)+"\n")
        return self.retry_pending()

    def retry_pending(self):
        """A failed commit never marks snapshots as uploaded or deletes them."""
        success = True
        for plan in sorted(self.queue.glob("*/upload.json")):
            stage = plan.parent
            try:
                manifest = json.loads(plan.read_text())
                if manifest["repo_id"] != self.repo_id or manifest["prefix"] != self.prefix:
                    raise ValueError("Pending snapshot destination mismatch")
                names = list(manifest["files"])+[manifest["metadata_file"]]
                operations = []
                for name in names:
                    file = (stage/name).resolve()
                    if stage.resolve() not in file.parents:
                        raise ValueError("Invalid staged file path")
                    if name in manifest["files"] and hashlib.sha256(file.read_bytes()).hexdigest() != manifest["files"][name]:
                        raise ValueError("Staged file changed; refusing upload")
                    operations.append(CommitOperationAdd(path_in_repo=self.prefix+"/"+name,
                                                         path_or_fileobj=str(file)))
                # Recheck before every commit in case visibility changed mid-run.
                self._require_private()
                self.api.create_commit(repo_id=self.repo_id, repo_type="model",
                    operations=operations,
                    commit_message=f"Save {self.run_dir.name} checkpoint {manifest['iteration']}")
            except Exception as exc:
                success = False
                print(f"[HF] Upload pending ({type(exc).__name__}); checkpoint retained at {stage}. Retry at next save or with the checkpoint_upload module.", flush=True)
            else:
                shutil.rmtree(stage)
                print(f"[HF] Uploaded checkpoint {manifest['iteration']} to private {self.repo_id}/{self.prefix}", flush=True)
        return success


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Retry staged private HF model uploads; no training")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    uploader = PrivateCheckpointUploader(args.repo, args.run_dir)
    if not uploader.retry_pending():raise SystemExit(1)


if __name__ == "__main__":main()
