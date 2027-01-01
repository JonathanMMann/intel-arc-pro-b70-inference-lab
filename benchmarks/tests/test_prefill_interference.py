"""Offline checks for phase token accounting and intentional stream cancellation."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import threading
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec = importlib.util.spec_from_file_location("prefill_interference",ROOT/"run_prefill_interference.py")
interference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interference)


class Tests(unittest.TestCase):
    def test_saved_workload_replays_exact_requests_and_rejects_modified_payload(self):
        payload={"model":"local","messages":[{"role":"user","content":"unchanged reference"}],"max_tokens":32768}
        item={"request":payload,"request_sha256":interference.sweep.sha(payload),"tokenizer_prompt_tokens":32768}
        data={"incumbents":{"32768":[item]},"cells":[{"count":1,"incumbent_depth":32768,"item":item,"repeat":0,"cache_mode":"fresh","target":32768}]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"workload.json";path.write_text(json.dumps(data))
            groups,cells=interference.load_workload(path,"local")
            self.assertEqual(groups[32768][0]["request"],payload)
            self.assertEqual(cells,data["cells"])
            data["cells"][0]["item"]["request"]["messages"][0]["content"]="changed reference"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"digest"):
                interference.load_workload(path,"local")

    def test_native_slot_deltas_count_only_incumbents_with_exact_tick_bounds(self):
        def tick(t,a,b,new):
            return {"received":t,"tick":{"t_ms":1000*t,"slots":[
                {"slot":1,"state":"decode","tokens":a},
                {"slot":2,"state":"decode","tokens":b},
                {"slot":3,"state":"prefill","tokens":new}]}}
        ticks=[tick(1,100,200,1000),tick(2,150,260,2000),tick(3,180,310,3000)]
        events=[[(1,{"choices":[{"delta":{"content":"a"}}]})]]*2
        result=interference.phase_summary(events,.5,3.5,ticks,{1,2})
        self.assertEqual(result["aggregate_incumbent_tps"],95)
        self.assertEqual(result["native_window_seconds"],2)
        self.assertEqual(result["streams"][0]["tokens"],80)
        short=interference.phase_summary(events,1.1,1.2,ticks,{1,2})
        self.assertIsNone(short["aggregate_incumbent_tps"])

    def test_phase_rate_includes_empty_stall_intervals(self):
        steps=[{"time":1,"tokens":4},{"time":4,"tokens":2}]
        result=interference.window(steps,0,5)
        self.assertEqual(result["tokens_per_s"],1.2)
        self.assertEqual(result["max_silence_s"],3)
        empty=interference.window([],2,4)
        self.assertEqual(empty["tokens_per_s"],0)
        self.assertEqual(empty["max_silence_s"],2)

    def test_intentional_cancel_keeps_partial_events_without_claiming_full_usage(self):
        sweep=interference.sweep
        stop=threading.Event()
        events=[{"choices":[{"delta":{"content":"a"}}]},
                {"choices":[{"delta":{"content":"b"}}]}]
        response=io.BytesIO(("\n".join("data: "+json.dumps(e) for e in events)+"\n").encode())
        item={"request":{"messages":[],"max_tokens":100},"tokenizer_prompt_tokens":10}
        def callback(t,event): stop.set()
        with patch.object(sweep.urllib.request,"urlopen",return_value=response):
            row=sweep.stream("http://offline.invalid",item,1,callback,stop)
        self.assertEqual(row["status"],"cancelled_by_design")
        self.assertIsNone(row["completion_tokens"])
        self.assertIsNone(row["decode_tps"])
        self.assertEqual(len(row["events"]),1)
        self.assertIsNone(row["error"])


if __name__=="__main__": unittest.main()
