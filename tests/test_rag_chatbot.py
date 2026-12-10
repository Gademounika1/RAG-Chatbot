import unittest

from rag_chatbot import RAGChatbot, REFUSAL_ANSWER, record_to_text


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        return texts


class FakeIndex:
    def __init__(self, scores, indices):
        self.scores = scores
        self.indices = indices

    def search(self, query_vector, top_k):
        return [self.scores[:top_k]], [self.indices[:top_k]]


class RAGChatbotTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"question": "When is the deadline?", "answer": "The deadline is March 1."},
            {"question": "What is tuition?", "answer": "Tuition is $12,400 per semester."},
        ]
        self.generated = []

        def generate(context, question):
            self.generated.append((context, question))
            return "The priority deadline is March 1. [FAQ record 1]"

        self.generate = generate

    def test_answers_from_retrieved_record_and_returns_source(self):
        chatbot = RAGChatbot(
            self.records,
            FakeEmbedder(),
            FakeIndex([0.82, 0.51], [0, 1]),
            self.generate,
            top_k=2,
            min_similarity=0.35,
        )

        answer, sources = chatbot.answer("When is the application deadline?")

        self.assertIn("March 1", answer)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["source"], "FAQ record 1")
        self.assertIn("question: When is the deadline?", self.generated[0][0])

    def test_refuses_when_no_retrieved_record_meets_threshold(self):
        chatbot = RAGChatbot(
            self.records,
            FakeEmbedder(),
            FakeIndex([0.21, 0.14], [0, 1]),
            self.generate,
            min_similarity=0.35,
        )

        answer, sources = chatbot.answer("Tell me about a topic not in these FAQs")

        self.assertEqual(answer, REFUSAL_ANSWER)
        self.assertEqual(sources, [])
        self.assertEqual(self.generated, [])

    def test_blank_question_refuses_without_calling_model(self):
        chatbot = RAGChatbot(
            self.records,
            FakeEmbedder(),
            FakeIndex([0.82], [0]),
            self.generate,
        )

        answer, sources = chatbot.answer("  ")

        self.assertEqual(answer, REFUSAL_ANSWER)
        self.assertEqual(sources, [])
        self.assertEqual(self.generated, [])

    def test_record_text_includes_each_field(self):
        self.assertEqual(
            record_to_text({"question": "Q?", "answer": "A."}),
            "question: Q? | answer: A.",
        )

    def test_empty_model_response_is_an_explicit_error(self):
        chatbot = RAGChatbot(
            self.records,
            FakeEmbedder(),
            FakeIndex([0.82], [0]),
            lambda context, question: " ",
        )

        with self.assertRaisesRegex(RuntimeError, "empty answer"):
            chatbot.answer("When is the deadline?")


if __name__ == "__main__":
    unittest.main()
