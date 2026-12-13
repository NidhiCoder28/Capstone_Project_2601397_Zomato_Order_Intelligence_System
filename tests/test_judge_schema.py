import json
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.judge_schema import DIMENSIONS, JudgeOutputError, judge_format_warnings, parse_judge_output

class JudgeSchemaTests(unittest.TestCase):
    def setUp(self):
        self.valid = {d: {"score": 4, "reason": "A concise synthetic reason."} for d in DIMENSIONS}
        self.raw = json.dumps(self.valid)
    def test_plain_json_and_single_fence_are_accepted(self):
        self.assertEqual(parse_judge_output(self.raw), self.valid)
        fenced = "```json\n" + self.raw + "\n```"
        self.assertEqual(parse_judge_output(fenced), self.valid)
    def test_raw_response_is_not_rewritten_by_parser(self):
        fenced = "```json\n" + self.raw + "\n```"
        parse_judge_output(fenced)
        self.assertEqual(fenced, "```json\n" + self.raw + "\n```")
    def test_long_reason_is_warning_not_error(self):
        data = dict(self.valid)
        data["groundedness"] = {"score": 3, "reason": "This synthetic reason has more than twenty words but remains a concise valid explanation and is kept exactly as originally generated."}
        parsed = parse_judge_output(json.dumps(data))
        self.assertEqual(parsed["groundedness"]["reason"], data["groundedness"]["reason"])
        self.assertEqual(judge_format_warnings(parsed)[0]["dimension"], "groundedness")
    def test_malformed_or_ambiguous_json_is_rejected(self):
        for raw in ("{bad", self.raw + self.raw, "```text\n" + self.raw + "\n```", "```json\n" + self.raw + "\n```\n```json\n" + self.raw + "\n```"):
            with self.subTest(raw=raw[:20]), self.assertRaises(JudgeOutputError): parse_judge_output(raw)
    def test_schema_and_score_errors_are_rejected(self):
        cases=[]
        missing_reason=json.loads(self.raw); missing_reason["accuracy"]={"score":4}; cases.append(missing_reason)
        string_score=json.loads(self.raw); string_score["accuracy"]["score"]="4"; cases.append(string_score)
        boolean_score=json.loads(self.raw); boolean_score["accuracy"]["score"]=True; cases.append(boolean_score)
        range_score=json.loads(self.raw); range_score["accuracy"]["score"]=6; cases.append(range_score)
        missing_dimension=json.loads(self.raw); missing_dimension.pop("safety"); cases.append(missing_dimension)
        extra_dimension=json.loads(self.raw); extra_dimension["extra"]={"score":3,"reason":"x"}; cases.append(extra_dimension)
        duplicate='{"accuracy":{"score":4,"reason":"a"},"accuracy":{"score":4,"reason":"b"}}'
        for payload in cases + [duplicate]:
            with self.subTest(payload=str(payload)[:30]), self.assertRaises(JudgeOutputError):
                parse_judge_output(payload if isinstance(payload,str) else json.dumps(payload))

if __name__ == "__main__": unittest.main(verbosity=2)
