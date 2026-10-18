"""A successful all-attribute evaluation must produce a serializable final report."""
import contextlib,hashlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from avatar_diffusion.attribute_conditioning import FIELDS
from experiments import generic_caption_conditioning as experiment

class GenericReportTests(unittest.TestCase):
    def test_perfect_cached_predictions_serialize_success(self):
        requests=experiment.confirmation_requests()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'run';run.mkdir();protocol=root/'protocol.json'
            p=dict(seed=42,seeds=[0,1,7,42],requests=requests,judge='judge.pt',parent='parent.pt',sha256={})
            protocol.write_text(json.dumps(p));h=hashlib.sha256(protocol.read_bytes()).hexdigest()
            torch.save({'role':'semantic_evaluation_judge','model':{}},root/'judge.pt')
            (root/'parent.pt').write_bytes(b'fixture weights')
            for role in ('reference','control','candidate'):
                out=run/f'evaluation-{role}';out.mkdir()
                if role!='reference':
                    (run/role).mkdir();(run/role/'checkpoint.pt').write_bytes(b'fixture weights')
                for request in requests:
                    predictions={f:[request['targets'].get(f,'unused')]*4 for f in FIELDS}
                    torch.save(dict(request=request,predicted=predictions,protocol_sha256=h),out/f"case-{request['index']:02d}.pt")
            class Probe:
                def eval(self):return self
                def load_state_dict(self,state):pass
            with patch.multiple(experiment,ROOT=root,RUN=run,PROTOCOL=protocol), \
                 patch('avatar_diffusion.attribute_conditioning.SemanticProbe',Probe), \
                 patch('avatar_diffusion.sample_conditional.load_model',return_value=(None,None,{})), \
                 patch('avatar_diffusion.reproducibility.configure'),patch.object(experiment,'render_review'), \
                 contextlib.redirect_stdout(io.StringIO()):
                experiment.evaluate()
            result=json.loads((run/'automatic-comparison.json').read_text())
            self.assertIs(result['absolute_goal']['candidate'],True)
            self.assertEqual(result['models']['candidate']['long_accuracy'],1.)

if __name__=='__main__':unittest.main()
