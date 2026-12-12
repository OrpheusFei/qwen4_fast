import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import make_handler


def run_stream(token_ids):
    ctx = Mock(
        stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
        tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
    )
    ctx.encode_chat.return_value = ([1], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.worker.stream_tokens.return_value = [("tokens", token_ids), ("done", {})]
    handler = Mock()
    events = []
    handler._send_sse_event = lambda key, obj: events.append(obj) or True
    make_handler(ctx)._handle_openai_responses(
        handler, dict(input="test", stream=True, max_output_tokens=128))
    return events


def ids(text):
    return list(map(ord, text))


TOOL = [501, *ids("<function=demo></function>"), 502]


class ResponsesStreamOrderTests(unittest.TestCase):
    def check_order(self, token_ids, expected_types):
        events = run_stream(token_ids)
        added = [e for e in events if e["type"] == "response.output_item.added"]
        self.assertEqual([e["item"]["type"] for e in added], expected_types)
        self.assertEqual([e["output_index"] for e in added],
                         list(range(len(expected_types))))
        added_idx = {e["item"]["id"]: e["output_index"] for e in added}
        for e in events:
            if e["type"] == "response.output_item.done":
                self.assertEqual(e["output_index"], added_idx[e["item"]["id"]])
            elif "item_id" in e:
                self.assertEqual(e["output_index"], added_idx[e["item_id"]])
        for e in events:
            if e["type"] in ("response.output_text.delta", "response.output_text.done"):
                self.assertEqual(e["output_index"], expected_types.index("message"))
        final = events[-1]["response"]["output"]
        self.assertEqual([x["type"] for x in final], expected_types)
        self.assertEqual([x["id"] for x in final], [e["item"]["id"] for e in added])

    def test_text_before_tool(self):
        self.check_order(ids("ok") + TOOL, ["message", "function_call"])

    def test_tool_before_text(self):
        self.check_order(TOOL + ids("ok"), ["function_call", "message"])

    def test_multiple_tools_before_text(self):
        self.check_order(TOOL + TOOL + ids("ok"),
                         ["function_call", "function_call", "message"])

    def test_multiple_tools_after_text(self):
        self.check_order(ids("ok") + TOOL + TOOL,
                         ["message", "function_call", "function_call"])


if __name__ == "__main__":
    unittest.main()
