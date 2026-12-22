"""Qwen2/Qwen3 byte-level BPE tokenizer: model-free checks with an inline vocabulary.

Set FLINT_QWEN_TOKENIZER to a Qwen3 `tokenizer.json` to also compare full chat-template
IDs against Hugging Face transformers 5.x (`apply_chat_template(..., enable_thinking=False)`).
"""
from std.testing import assert_equal, assert_true
from flint.assets.json import parse_json
from flint.ml.qwen_tokenizer import (
    QwenTokenizer,
    qwen3_chat_text,
    qwen_byte_chars,
    qwen_pretokenize,
)
from flint.ml.ultratex_text import ultratex_empty_tokens
from flint.platform.os import env_now, file_size


def _same(a: List[Int], b: List[Int]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(a[i], b[i])


def _split(text: String, expected: List[String]) raises:
    var got = qwen_pretokenize(text)
    assert_equal(len(got), len(expected))
    for i in range(len(got)):
        assert_equal(got[i], expected[i])


def _inline() raises -> QwenTokenizer:
    # Byte-level symbols: "Ġ" is the space byte, "Ċ" the newline byte.
    var json = String(
        '{"model":{"type":"BPE","vocab":{'
        '"u":84,"s":82,"e":68,"r":81,"a":64,"i":72,"t":83,"n":77,"Ċ":198,"ĠĠ":256,'
        '"us":355,"er":261,"user":872,"as":300,"ss":778,"ass":395,"ist":380,"ant":517,"assist":77089,'
        '"assistant":77091,"ĊĊ":271,"Ġ":220,"in":258,"Ġt":259,"Ġa":264,"Ġan":458,"Ġant":3196},'
        '"merges":[["u","s"],["e","r"],["us","er"],["a","s"],["s","t"],["Ċ","Ċ"],'
        '"i n",["Ġ","t"],["Ġ","a"],["Ġa","n"],["Ġan","t"],["as","s"],["i","st"],["a","n"],["an","t"],'
        '["ass","ist"],["assist","ant"],["Ġ","Ġ"]]},'
        '"added_tokens":[{"id":151643,"content":"<|endoftext|>","special":true},'
        '{"id":151644,"content":"<|im_start|>","special":true},'
        '{"id":151645,"content":"<|im_end|>","special":true},'
        '{"id":151667,"content":"<think>","special":false},'
        '{"id":151668,"content":"</think>","special":false}]}'
    )
    var data = List[UInt8]()
    data.extend(json.as_bytes())
    return QwenTokenizer(parse_json(data))


def test_byte_table() raises:
    var t = qwen_byte_chars()
    assert_equal(t[33], "!")
    assert_equal(t[126], "~")
    assert_equal(t[32], "Ġ")  # U+0120
    assert_equal(t[10], "Ċ")  # U+010A
    assert_equal(t[0], "Ā")  # U+0100
    assert_equal(t[173], "Ń")  # U+0143: the soft hyphen is remapped after the 67 control bytes
    assert_equal(t[255], "ÿ")


def test_pretokenize() raises:
    _split("hooded ranger", ["hooded", " ranger"])
    _split("A cat's toy, 3 balls!!\n\nNew  line", ["A", " cat", "'s", " toy", ",", " ", "3", " balls", "!!\n\n", "New", " ", " line"])
    _split("they're I'M", ["they", "'re", " I", "'M"])
    _split("12 x²", ["1", "2", " x", "²"])
    _split("a\r\n\r\nb   \n c", ["a", "\r\n\r\n", "b", "   \n", " c"])
    _split("end  ", ["end", "  "])
    _split("\tTab", ["\tTab"])


def test_inline_bpe() raises:
    var tok = _inline()
    _same(tok.encode("user"), [872])
    _same(tok.encode(" ant\n\n"), [3196, 271])
    _same(tok.encode("<|im_start|>assistant<|im_end|>"), [151644, 77091, 151645])
    # The empty prompt reproduces UltraTex's built-in empty conditioning.
    _same(tok.chat_ids(""), ultratex_empty_tokens())
    assert_equal(
        qwen3_chat_text("x"),
        "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    )
    assert_equal(len(tok.chat_ids("", 5)), 5)


def test_reference_tokenizer() raises:
    var path = env_now("FLINT_QWEN_TOKENIZER")
    if path.byte_length() == 0 or file_size(path) <= 0:
        print("  (set FLINT_QWEN_TOKENIZER to compare with the released Qwen3 vocabulary)")
        return
    var tok = QwenTokenizer(path)
    var head: List[Int] = [151644, 872, 198]
    var tail: List[Int] = [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
    var cases = List[String]()
    var bodies = List[List[Int]]()
    cases.append("")
    bodies.append(List[Int]())
    cases.append("hooded ranger with a longbow")
    bodies.append([5694, 291, 78059, 448, 264, 1293, 15439])
    cases.append("A cat's toy, 3 balls!!\n\nNew  line\tTab  end  ")
    bodies.append([32, 8251, 594, 21357, 11, 220, 18, 20332, 24796, 3564, 220, 1555, 197, 8582, 220, 835, 256])
    cases.append("Héllo wörld — naïve café 123456 ½ x²")
    bodies.append([39, 18503, 385, 289, 9416, 507, 1959, 94880, 586, 51950, 220, 16, 17, 18, 19, 20, 21, 220, 26062, 856, 29456])
    cases.append("  leading spaces and 'LL contractions they're I'M")
    bodies.append([220, 6388, 12621, 323, 364, 4086, 6027, 4020, 807, 2299, 358, 27603])
    cases.append("日本語のテキスト and 中文 mixed")
    bodies.append([101059, 102819, 15767, 56833, 61803, 70534, 323, 72858, 16744, 9519])
    cases.append("emoji 🙂👍 ok?!")
    bodies.append([37523, 27484, 144349, 5394, 25984])
    cases.append("a\r\n\r\nb   \n c")
    bodies.append([64, 871, 65, 5872, 272])
    for i in range(len(cases)):
        var want = head.copy()
        want.extend(bodies[i].copy())
        want.extend(tail.copy())
        _same(tok.chat_ids(cases[i]), want)
    print("  released Qwen3 vocabulary matches transformers on", len(cases), "prompts")


def main() raises:
    test_byte_table()
    test_pretokenize()
    test_inline_bpe()
    test_reference_tokenizer()
    print("test_flint_v5_qwen_tokenizer: OK")
