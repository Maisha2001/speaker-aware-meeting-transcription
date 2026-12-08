"""Record the shipped aggregate results in a local MLflow experiment."""
import argparse
import hashlib
import json
from pathlib import Path

from mlflow.tracking import MlflowClient


def track(directory):
    root = Path(__file__).resolve().parents[1]
    client = MlflowClient(tracking_uri=directory.resolve().as_uri())
    name = "speaker-aware-meeting-transcription"
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
    files = sorted((root / "results").glob("*.json"))
    final = json.loads((root / "results/final-evaluation.json").read_text())
    service = json.loads((root / "results/service.json").read_text())
    metrics = {"service_first_text_s": service["first_streamed_text_seconds"],
               "service_complete_s": service["upload_to_completion_seconds"],
               "switch_wer": final["constructed_switch"]["whole"]["wer"]}
    for mode, record in final["conditions"].items():
        metrics.update({mode + "_wer": record["wer"]["wer"], mode + "_der": record["collar_025"]["all"]["der"],
                        mode + "_overlap_der": record["collar_025"]["overlap"]["der"], mode + "_rtf": record["asr_rtf"]})
    run = client.create_run(experiment_id, tags={"mlflow.runName": "v1.0.0 evaluation"})
    rid = run.info.run_id
    try:
        client.log_param(rid, "default_model", "faster-whisper-tiny")
        client.log_param(rid, "known_speakers", final["known_speakers"])
        for key, value in metrics.items():
            client.log_metric(rid, key, value)
        for path in files:
            client.log_artifact(rid, str(path), artifact_path="results")
            client.log_param(rid, path.stem + "_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
        if client.get_run(rid).data.metrics != metrics:
            raise RuntimeError("Recorded metrics differ from the source reports")
        client.set_terminated(rid)
    except Exception:
        client.set_terminated(rid, status="FAILED")
        raise
    return rid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(track(parser.parse_args().directory))
