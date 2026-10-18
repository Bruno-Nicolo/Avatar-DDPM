"""Each experiment's short report must use its own inputs, hashes and output path."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from avatar_diffusion.attribute_conditioning import SemanticProbe
from experiments.partial_semantic_conditioning import judge_short

class ReportPathTests(unittest.TestCase):
    def test_short_report_uses_explicit_run_and_never_touches_global_run(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'requested';wrong=root/'unrelated';(run/'judge').mkdir(parents=True)
            torch.save({'role':'semantic_evaluation_judge','model':SemanticProbe().state_dict()},run/'judge/probe.pt')
            torch.save(torch.zeros(2,32,3,32,32),run/'short-samples.pt')
            (run/'short-column-key.json').write_text(json.dumps(['candidate','control']))
            requests=[{'prompt':'test','seed':i,'requested':{'facial_hair':'absent','hair_length':'short','hair_texture':'straight'}} for i in range(32)]
            (run/'short-requests.json').write_text(json.dumps(requests))
            with patch('experiments.partial_semantic_conditioning.RUN',wrong):report=judge_short(run)
            self.assertTrue((run/'short-automatic.json').exists())
            self.assertFalse(wrong.exists())
            self.assertEqual(report['pixels_sha256'],hashlib.sha256((run/'short-samples.pt').read_bytes()).hexdigest())
            self.assertEqual(report['judge_sha256'],hashlib.sha256((run/'judge/probe.pt').read_bytes()).hexdigest())

if __name__=='__main__':unittest.main()
