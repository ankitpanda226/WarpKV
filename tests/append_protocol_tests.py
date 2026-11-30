"""CPU contracts for the matched three-path append study."""
from pathlib import Path
import copy
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from append_benchmark import paths_for,validate_record,SHAPES,STEPS

class AppendProtocolTests(unittest.TestCase):
    def record(self,trial):
        order=paths_for(trial,True)
        return dict(shape=list(SHAPES[0]),trial=trial,seed=6100+trial,steps=STEPS,splits=8,
            order=order,rows=[dict(path=p,sequence_wall_ms=1.) for p in order],
            validation_errors=dict(cuda=0.,torch=0.))

    def test_balanced_rotation(self):
        orders=[paths_for(i,True) for i in range(6)]
        for path in ('append_cuda','append_torch','repack'):
            for position in range(3):self.assertEqual(sum(o[position]==path for o in orders),2)
        for trial in range(6):validate_record(self.record(trial),SHAPES[0],trial,True)

    def test_original_two_path_protocol(self):
        for trial in range(6):
            record=self.record(trial);record['order']=paths_for(trial)
            record['rows']=[dict(path=p,sequence_wall_ms=1.) for p in record['order']]
            record['max_abs_error']=0.
            validate_record(record,SHAPES[0],trial)

    def test_reject_incomplete_or_mislabeled_evidence(self):
        good=self.record(0)
        changes=(('shape',[1,1,1,1]),('seed',0),('steps',32),('splits',4),
                 ('order',list(reversed(good['order']))),('rows',good['rows'][:2]),
                 ('validation_errors',dict(cuda=0.)),('validation_errors',dict(cuda=float('nan'),torch=0.)))
        for key,value in changes:
            bad=copy.deepcopy(good);bad[key]=value
            with self.assertRaises(ValueError):validate_record(bad,SHAPES[0],0,True)
        for value in (0.,-1.,float('nan'),float('inf')):
            bad=copy.deepcopy(good);bad['rows'][0]['sequence_wall_ms']=value
            with self.assertRaises(ValueError):validate_record(bad,SHAPES[0],0,True)

if __name__=='__main__':unittest.main()
