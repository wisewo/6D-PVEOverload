import unittest
from argparse import Namespace
from model1_stage2_plan import jobs, source_ok, result_ok, DATASET_ID, SOURCE_COMMIT, TRAIN, VAL, FEATURES, TARGETS
from model1_stage2 import verify_invocation


class Stage2Tests(unittest.TestCase):
    def test_plan(self):
        items = list(jobs())
        self.assertEqual(len(items),20)
        self.assertEqual(len(dict(items)),20)
        self.assertEqual(sum(s["kind"]=="cross" for _,s in items),12)
        self.assertEqual(sum(s["kind"]=="pooled" for _,s in items),6)
        self.assertEqual(sum(s["kind"]=="baseline" for _,s in items),2)
        for n,s in items:
            args=Namespace(**s,source_task_id="source")
            self.assertEqual(verify_invocation(args,n),s)
            args.train_datasets="wrong"
            with self.assertRaises(RuntimeError):
                verify_invocation(args,n)

    def test_source_report(self):
        r={"schema":"model1-v1","commit":SOURCE_COMMIT,"dataset_id":DATASET_ID,
           "history":24,"horizon":6,"inputs":TARGETS["joint"],"targets":TARGETS["joint"],
           "config":{"model":"persistence","mode":"joint","train_datasets":"alibaba",
                     "eval_datasets":"","smoke":0,"train_cap_per_dataset":0,
                     "use_max":0,"ma_window":24,"seed":20261209},
           "epochs_completed":0,"train_samples":{"alibaba":TRAIN["alibaba"]},
           "validation":{"alibaba":{"samples":VAL["alibaba"]}},
           "train_stats":{"features":FEATURES}}
        self.assertTrue(source_ok(r,"persistence","joint","alibaba"))
        self.assertFalse(source_ok(r,"persistence","joint","borg"))

    def test_cross_report_contract_before_json_serialization(self):
        from model1 import feature_names
        for name,spec in jobs():
            if spec["kind"] != "cross":
                continue
            inputs,targets=feature_names(spec["mode"], False)
            self.assertIsInstance(inputs,tuple)
            self.assertIsInstance(targets,tuple)
            r={"schema":"model1-cross-v1","commit":"revision","dataset_id":DATASET_ID,
               "config":dict(spec,source_task_id="source"),
               "history":24,"horizon":6,"inputs":list(inputs),"targets":list(targets),
               "train_samples":{spec["train_datasets"]:TRAIN[spec["train_datasets"]]},
               "epochs_completed":10,"source_task_id":"source",
               "validation":{spec["eval_datasets"]:{"samples":VAL[spec["eval_datasets"]]}}}
            self.assertTrue(result_ok(r,spec,"revision","source"))
            r["inputs"]=inputs
            self.assertFalse(result_ok(r,spec,"revision","source"))


if __name__ == "__main__":
    unittest.main()
