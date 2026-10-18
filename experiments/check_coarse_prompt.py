"""Reproduce a requested coarse attribute from exact prompt text and a fixed seed."""
import argparse,json
from pathlib import Path
import torch
from avatar_diffusion.attribute_conditioning import SemanticProbe,LABELS
from avatar_diffusion.sample_conditional import load_model,sample_prompt,save_image
from avatar_diffusion.reproducibility import configure
from experiments.evaluate_practical_conditioning import predict,digest,write,groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--judge',type=Path,required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--targets',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args();targets=json.loads(args.targets)
    if not targets or any(f not in LABELS or c not in groups(f) for f,c in targets.items()):raise ValueError('Unknown requested category')
    configure(42,4);model,vocab,_=load_model(args.checkpoint)
    saved=torch.load(args.judge,weights_only=True)
    if saved['role']!='semantic_evaluation_judge' or saved['labels']!=LABELS:raise ValueError('Expected frozen evaluation judge')
    judge=SemanticProbe().eval();judge.load_state_dict(saved['model'])
    with torch.no_grad():
        image=sample_prompt(model,vocab,args.prompt,args.seed);logits=judge(image[None])
    predictions={f:predict(logits,f)[0] for f in targets}
    result=dict(prompt=args.prompt,seed=args.seed,targets=targets,predicted=predictions,
                correct={f:predictions[f]==c for f,c in targets.items()},checkpoint_sha256=digest(args.checkpoint),judge_sha256=digest(args.judge),
                limitation='Automatic reproduction only; visual review and classifier class reliability remain necessary.')
    args.output.parent.mkdir(parents=True,exist_ok=True);save_image(image,args.output.with_suffix('.png'));write(args.output,result)
    print(json.dumps(result,indent=2))
    if args.check and not all(result['correct'].values()):raise SystemExit(1)


if __name__=='__main__':main()
