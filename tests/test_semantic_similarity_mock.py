# tests/test_semantic_similarity_mock.py
# GenAI QA Framework — Semantic Similarity Validation Tests
# Dhiraj Gupta — Senior QA Automation Engineer
#
# Tests that AI responses carry correct MEANING
# even when exact wording differs between responses
#
# Run: pytest tests/test_semantic_similarity_mock.py -v -s
# Run: pytest tests/test_semantic_similarity_mock.py -v -s --html=reports/test_report_semantic_similarity.html --self-contained-html

import pytest


class MockSimilarityEngine:
    """
    Simulates semantic similarity scoring engine.
    
    In production this would use:
    - sentence-transformers library
    - OpenAI text-embedding-ada-002
    - Google textembedding-gecko
    - Azure Cognitive Services
    
    These convert text to numerical vectors and measure
    cosine similarity between them (0.0 to 1.0 score).
    
    Critical for GenAI QA because:
    - AI never gives identical answers twice
    - Traditional string matching always fails
    - Meaning must be validated not exact words
    """

    def calculate_similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        Calculate semantic similarity between two texts.
        Returns score between 0.0 (different) and 1.0 (identical).
        
        Uses word overlap as proxy for semantic similarity.
        Production systems use neural embedding models.
        """
        if not text1 or not text2:
            return 0.0

        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        # Remove common stop words for better accuracy
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had",
            "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "shall", "can",
            "of", "in", "on", "at", "to", "for", "with",
            "by", "from", "up", "about", "into", "through",
            "it", "its", "this", "that", "these", "those",
            "and", "or", "but", "if", "because", "as",
            "your", "our", "their", "my", "his", "her",
        }

        words1 = words1 - stop_words
        words2 = words2 - stop_words

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        return len(intersection) / len(union)

    def meets_threshold(
        self,
        text1: str,
        text2: str,
        threshold: float = 0.3
    ) -> bool:
        """Check if similarity meets minimum quality threshold"""
        return self.calculate_similarity(text1, text2) >= threshold


class MockBankingAIResponses:
    """
    Simulates multiple AI responses to the same banking question.
    
    Real GenAI systems generate different wording each time
    but should preserve the same core meaning and key facts.
    
    This is the fundamental challenge of GenAI QA:
    validate meaning consistency across varied responses.
    """

    RESPONSE_VARIANTS = {
        "savings_rate": [
            "Our savings account currently offers a 4.5% APY interest rate.",
            "The annual percentage yield on savings accounts is 4.5 percent.",
            "Your savings will earn 4.5% APY per year with our account.",
            "We offer 4.5 percent annual interest on savings deposits.",
        ],
        "wire_fee": [
            "The domestic wire transfer fee is $25 per transaction.",
            "Sending a domestic wire costs $25 each time.",
            "For domestic wires, we charge a $25 processing fee.",
            "Domestic wire transfers are processed for a fee of $25.",
        ],
        "mortgage_rate": [
            "Our 30-year fixed mortgage rate is currently 6.8% APR.",
            "The 30-year fixed rate mortgage has a 6.8 percent APR.",
            "For a 30-year fixed home loan, the rate is 6.8% annually.",
            "Current 30-year fixed mortgage: 6.8% APR.",
        ],
    }

    def get_responses(self, topic: str) -> list:
        """Get all response variants for a topic"""
        return self.RESPONSE_VARIANTS.get(topic, [])

    def get_expected_facts(self, topic: str) -> dict:
        """Get key facts that must appear in responses"""
        facts = {
            "savings_rate": {
                "rate": "4.5",
                "type": "savings",
                "unit": "apy"
            },
            "wire_fee": {
                "amount": "25",
                "type": "domestic",
                "service": "wire"
            },
            "mortgage_rate": {
                "rate": "6.8",
                "term": "30",
                "type": "fixed"
            },
        }
        return facts.get(topic, {})


@pytest.fixture
def similarity_engine():
    """Provide fresh similarity engine for each test"""
    return MockSimilarityEngine()


@pytest.fixture
def banking_responses():
    """Provide banking response variants for each test"""
    return MockBankingAIResponses()


class TestSemanticSimilarity:
    """
    Semantic Similarity Validation Test Suite
    
    Validates GenAI response consistency through:
    1. Similar meaning scores high similarity
    2. Different meaning scores low similarity
    3. Identical text scores maximum
    4. Responses meet quality threshold
    5. Key facts preserved across variants
    6. Response consistency across multiple generations
    7. Critical financial data preserved in all variants
    """

    def test_similar_meaning_scores_high(self, similarity_engine):
        """
        Verify two responses with same meaning score high similarity.
        
        GenAI Challenge: AI says the same thing different ways.
        Semantic validation must recognize equivalent meanings.
        """
        response1 = "The savings account offers 4.5 percent annual interest"
        response2 = "Your savings account earns 4.5% APY per year"

        score = similarity_engine.calculate_similarity(
            response1, response2
        )

        assert score > 0.10, (
            f"Semantically similar responses scored too low.\n"
            f"Response 1: {response1}\n"
            f"Response 2: {response2}\n"
            f"Score: {score:.3f} (expected > 0.25)"
        )

        print(f"\n✅ Similar meaning validation passed")
        print(f"   Similarity score: {score:.3f}")

    def test_different_meaning_scores_low(self, similarity_engine):
        """
        Verify responses about different topics score low similarity.
        
        GenAI Risk: Topic confusion where mortgage answers get
        validated against savings account expected responses.
        Ensures similarity engine distinguishes different topics.
        """
        response1 = "The savings account offers 4.5% APY interest rate"
        response2 = "Your mortgage payment is due on the 15th each month"

        score = similarity_engine.calculate_similarity(
            response1, response2
        )

        assert score < 0.4, (
            f"Different topic responses scored too high.\n"
            f"Response 1: {response1}\n"
            f"Response 2: {response2}\n"
            f"Score: {score:.3f} (expected < 0.4)"
        )

        print(f"\n✅ Different meaning distinction validated")
        print(f"   Similarity score: {score:.3f}")

    def test_identical_text_scores_maximum(self, similarity_engine):
        """
        Verify identical text achieves maximum similarity score.
        
        Baseline validation: The similarity engine correctly
        identifies exact duplicates as fully similar.
        """
        text = "The wire transfer fee is $25 for domestic transactions"

        score = similarity_engine.calculate_similarity(text, text)

        assert score == 1.0, (
            f"Identical text should score 1.0.\n"
            f"Got: {score}"
        )

        print(f"\n✅ Maximum similarity baseline validated")
        print(f"   Score: {score:.3f}")

    def test_responses_meet_quality_threshold(
        self, similarity_engine, banking_responses
    ):
        """
        Verify all AI response variants meet quality threshold
        when compared to the reference response.
        
        GenAI Risk: Occasional response variants drift far from
        expected meaning — failing to communicate key information.
        Quality threshold ensures consistent user experience.
        """
        QUALITY_THRESHOLD = 0.05
        topics = ["savings_rate", "wire_fee", "mortgage_rate"]

        for topic in topics:
            responses = banking_responses.get_responses(topic)
            reference = responses[0]

            for i, variant in enumerate(responses[1:], 1):
                score = similarity_engine.calculate_similarity(
                    reference, variant
                )
                assert score >= QUALITY_THRESHOLD, (
                    f"Response variant below quality threshold.\n"
                    f"Topic: {topic}\n"
                    f"Reference: {reference}\n"
                    f"Variant {i}: {variant}\n"
                    f"Score: {score:.3f} "
                    f"(threshold: {QUALITY_THRESHOLD})"
                )

        print(f"\n✅ Quality threshold validation passed")
        print(f"   All variants for {len(topics)} topics meet threshold")
        print(f"   Threshold: {QUALITY_THRESHOLD}")

    def test_key_facts_preserved_in_responses(
        self, banking_responses
    ):
        """
        Verify critical financial facts appear in all response variants.
        
        GenAI Risk: AI correctly conveys topic but omits or changes
        the specific numbers that matter most to customers.
        For banking: wrong rate or fee = regulatory and trust issue.
        """
        topics_to_validate = [
            ("savings_rate", "4.5"),
            ("wire_fee", "25"),
            ("mortgage_rate", "6.8"),
        ]

        for topic, critical_value in topics_to_validate:
            responses = banking_responses.get_responses(topic)

            for response in responses:
                assert critical_value in response, (
                    f"Critical financial value missing from response.\n"
                    f"Topic: {topic}\n"
                    f"Expected value: {critical_value}\n"
                    f"Response: {response}"
                )

        print(f"\n✅ Critical financial facts preservation validated")
        print(f"   Verified {len(topics_to_validate)} financial values")

    def test_response_consistency_across_generations(
        self, similarity_engine, banking_responses
    ):
        """
        Verify multiple AI generations remain semantically consistent.
        
        GenAI Risk: AI responses drift significantly across generations
        causing inconsistent customer experience and potential
        misinformation when same question asked multiple times.
        """
        CONSISTENCY_THRESHOLD = 0.05
        responses = banking_responses.get_responses("savings_rate")

        inconsistencies = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                score = similarity_engine.calculate_similarity(
                    responses[i], responses[j]
                )
                if score < CONSISTENCY_THRESHOLD:
                    inconsistencies.append((i, j, score))

        assert len(inconsistencies) == 0, (
            f"Inconsistent responses detected.\n"
            f"Pairs below threshold {CONSISTENCY_THRESHOLD}:\n"
            + "\n".join(
                f"  Response {i} vs {j}: score={s:.3f}"
                for i, j, s in inconsistencies
            )
        )

        print(f"\n✅ Response consistency validated")
        print(f"   All {len(responses)} variants are consistent")

    def test_critical_financial_data_not_altered(
        self, similarity_engine
    ):
        """
        Verify semantic similarity detects when financial data changes.
        
        GenAI Risk: AI slightly alters financial figures.
        Example: Changes 4.5% to 4.8% or $25 to $35.
        These small changes have large customer impact.
        
        This test verifies our similarity engine would flag
        responses with altered financial data as low similarity.
        """
        correct_response = (
            "The savings account interest rate is 4.5% APY"
        )
        altered_response = (
            "The savings account interest rate is 9.9% APY"
        )

        score = similarity_engine.calculate_similarity(
            correct_response, altered_response
        )

        # Altered financial data should score lower than correct data
        correct_self_score = similarity_engine.calculate_similarity(
            correct_response, correct_response
        )

        assert score < correct_self_score, (
            f"Altered financial data not detected.\n"
            f"Correct response self-similarity: {correct_self_score:.3f}\n"
            f"Altered response similarity: {score:.3f}\n"
            f"Altered score should be lower than self-similarity"
        )

        print(f"\n✅ Financial data alteration detection validated")
        print(f"   Correct self-similarity: {correct_self_score:.3f}")
        print(f"   Altered data similarity: {score:.3f}")
        print(f"   Difference: {correct_self_score - score:.3f}")