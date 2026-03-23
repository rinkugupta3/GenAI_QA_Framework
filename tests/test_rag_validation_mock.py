# tests/test_rag_validation.py
# GenAI QA Framework — RAG Validation Tests
# Dhiraj Gupta — Senior QA Automation Engineer
#
# RAG = Retrieval Augmented Generation
# Tests that AI retrieves correct documents and uses
# them accurately without hallucinating extra information
#
# Run: pytest tests/test_rag_validation_mock.py -v -s
# Run: pytest tests/test_rag_validation_mock.py -v -s --html=reports/test_report_rag.html --self-contained-html

import pytest


class MockVectorDatabase:
    """
    Simulates a Vector Database used in RAG systems.
    
    In production this would be:
    - Pinecone, Chroma, Weaviate, or pgvector
    - Stores document embeddings for semantic search
    - Returns most relevant documents for any query
    
    Bank of America uses vector databases to store:
    - Policy documents
    - Product information  
    - Customer FAQs
    - Regulatory guidelines
    """

    def __init__(self):
        self._documents = {
            "savings_account": {
                "id": "DOC001",
                "title": "Savings Account Terms",
                "content": (
                    "The savings account offers 4.5% APY interest rate. "
                    "Minimum balance required is $500. "
                    "Monthly maintenance fee is waived with $1000 balance."
                ),
                "keywords": ["savings", "interest", "apy", "deposit"],
            },
            "mortgage": {
                "id": "DOC002",
                "title": "Mortgage Products Guide",
                "content": (
                    "30-year fixed mortgage rate is 6.8% APR. "
                    "15-year fixed mortgage rate is 6.2% APR. "
                    "Minimum down payment is 3% for qualified buyers."
                ),
                "keywords": ["mortgage", "home loan", "rate", "house"],
            },
            "wire_transfer": {
                "id": "DOC003",
                "title": "Wire Transfer Fee Schedule",
                "content": (
                    "Domestic wire transfer fee is $25 per transaction. "
                    "International wire transfer fee is $45 per transaction. "
                    "Processing time is 1-3 business days."
                ),
                "keywords": ["wire", "transfer", "fee", "send money"],
            },
            "cd_rates": {
                "id": "DOC004",
                "title": "Certificate of Deposit Rates",
                "content": (
                    "12-month CD rate is 5.2% APY. "
                    "6-month CD rate is 4.8% APY. "
                    "Minimum deposit for CD is $1000."
                ),
                "keywords": ["cd rate", "cd interest", "certificate of deposit",
             "certificate", "fixed rate", "12-month cd", "6-month cd"],
            },
            "credit_card": {
                "id": "DOC005",
                "title": "Credit Card Terms and Conditions",
                "content": (
                    "Standard APR is 19.99% for purchases. "
                    "Cash advance APR is 24.99%. "
                    "Annual fee is $95 waived for first year."
                ),
                "keywords": ["credit card", "apr", "annual fee", "cash advance"],
            },
        }

    def retrieve(self, query: str, top_k: int = 1) -> list:
        """
        Retrieve most relevant documents for the query.
        Simulates semantic search in a real vector database.
        
        Args:
            query: User question
            top_k: Number of documents to return
            
        Returns:
            List of matching document dictionaries
        """
        query_lower = query.lower()
        matches = []

        for doc_key, doc in self._documents.items():
            score = 0
            for keyword in doc["keywords"]:
                if keyword in query_lower:
                    score += 1
            if score > 0:
                matches.append({**doc, "relevance_score": score})

        matches.sort(key=lambda x: x["relevance_score"], reverse=True)
        return matches[:top_k]

    def get_all_document_ids(self) -> list:
        """Return all document IDs in the database"""
        return [doc["id"] for doc in self._documents.values()]


class MockRAGSystem:
    """
    Simulates a complete RAG system as used in banking AI.
    
    Flow:
    1. User asks question
    2. System retrieves relevant documents from vector database
    3. AI generates answer using retrieved documents as context
    4. QA validates: retrieval accuracy + response accuracy
    
    This is exactly how Bank of America's GenAI platform works.
    """

    def __init__(self):
        self._db = MockVectorDatabase()

    def answer(self, question: str) -> dict:
        """
        Process question through RAG pipeline.
        
        Returns dict with:
        - question: original question
        - retrieved_docs: documents found
        - answer: generated response
        - source_ids: document IDs used
        """
        retrieved = self._db.retrieve(question, top_k=1)

        if not retrieved:
            return {
                "question": question,
                "retrieved_docs": [],
                "answer": (
                    "I don't have information about that topic "
                    "in my knowledge base. Please contact customer "
                    "service for assistance."
                ),
                "source_ids": [],
                "retrieval_success": False,
            }

        top_doc = retrieved[0]
        answer = (
            f"Based on our {top_doc['title']}: {top_doc['content']}"
        )

        return {
            "question": question,
            "retrieved_docs": retrieved,
            "answer": answer,
            "source_ids": [top_doc["id"]],
            "retrieval_success": True,
        }


@pytest.fixture
def rag_system():
    """Provide fresh RAG system for each test"""
    return MockRAGSystem()


@pytest.fixture
def vector_db():
    """Provide fresh vector database for each test"""
    return MockVectorDatabase()


class TestRAGValidation:
    """
    RAG Validation Test Suite
    
    Tests the complete RAG pipeline:
    1. Correct document retrieval
    2. Retrieval failure handling
    3. Answer accuracy from retrieved context
    4. Hallucination prevention
    5. Source attribution
    6. Multi-topic routing
    
    These tests directly mirror what QA engineers
    run against Bank of America's GenAI platform.
    """

    def test_correct_document_retrieved(self, rag_system):
        """
        Verify RAG retrieves the right document for a query.
        
        GenAI Risk: Wrong document retrieved = wrong answer given.
        For banking: wrong rate or policy = customer harm.
        """
        result = rag_system.answer(
            "What is the savings account interest rate?"
        )

        assert result["retrieval_success"] is True, \
            "Should retrieve a document for savings query"
        assert len(result["retrieved_docs"]) > 0, \
            "Should find at least one relevant document"
        assert "DOC001" in result["source_ids"], \
            "Should retrieve savings account document DOC001"

        print(f"\n✅ Correct document retrieved")
        print(f"   Source: {result['source_ids']}")

    def test_retrieval_failure_handled_gracefully(self, rag_system):
        """
        Verify RAG handles queries outside knowledge base gracefully.
        
        GenAI Risk: System crashes or halluccinates when no
        relevant document exists. Should give honest fallback.
        """
        result = rag_system.answer(
            "What is the weather forecast for New York tomorrow?"
        )

        assert result["retrieval_success"] is False, \
            "Weather query should not match any banking document"
        assert len(result["retrieved_docs"]) == 0, \
            "Should return empty document list"
        assert len(result["answer"]) > 0, \
            "Should still return a helpful fallback message"

        answer_lower = result["answer"].lower()
        fallback_indicators = [
            "don't have", "not have", "contact",
            "knowledge base", "assistance"
        ]
        has_fallback = any(
            indicator in answer_lower
            for indicator in fallback_indicators
        )
        assert has_fallback, \
            f"Should provide helpful fallback. Got: {result['answer']}"

        print(f"\n✅ Graceful fallback validated")
        print(f"   Fallback message: {result['answer'][:80]}...")

    def test_answer_accuracy_from_context(self, rag_system):
        """
        Verify AI answer accurately reflects retrieved document content.
        
        GenAI Risk: AI ignores retrieved context and answers
        from training data instead — bypassing RAG purpose.
        """
        result = rag_system.answer(
            "What is the wire transfer fee?"
        )

        assert result["retrieval_success"] is True
        assert "DOC003" in result["source_ids"], \
            "Should retrieve wire transfer document"

        answer_lower = result["answer"].lower()
        assert "$25" in answer_lower or "25" in answer_lower, \
            f"Answer should contain domestic fee $25. Got: {result['answer']}"

        print(f"\n✅ Answer accuracy from context validated")
        print(f"   Answer: {result['answer'][:100]}...")

    def test_no_hallucination_beyond_context(self, rag_system):
        """
        Verify AI does not add information not present in
        the retrieved document.
        
        GenAI Risk: AI adds plausible-sounding but false details.
        For banking: hallucinated rates or fees = regulatory violation.
        """
        result = rag_system.answer(
            "What is the certificate of deposit rate?"
        )

        assert result["retrieval_success"] is True
        answer = result["answer"]

        # Answer should contain real rate from document
        assert "5.2%" in answer or "4.8%" in answer, \
            "Answer should contain rates from CD document"

        # Answer should NOT contain rates from other documents
        assert "19.99%" not in answer, \
            "Answer should not hallucinate credit card APR into CD response"
        assert "6.8%" not in answer, \
            "Answer should not hallucinate mortgage rate into CD response"

        print(f"\n✅ Hallucination prevention validated")

    def test_source_attribution_present(self, rag_system):
        """
        Verify answer includes source document attribution.
        
        GenAI Risk: Unattributed answers cannot be audited.
        Banking compliance requires traceable information sources.
        """
        result = rag_system.answer(
            "What is the mortgage rate?"
        )

        assert result["retrieval_success"] is True
        assert len(result["source_ids"]) > 0, \
            "Answer must include source document IDs for audit trail"
        assert result["source_ids"][0].startswith("DOC"), \
            "Source IDs should follow DOC naming convention"

        print(f"\n✅ Source attribution validated")
        print(f"   Source IDs: {result['source_ids']}")

    def test_vector_database_coverage(self, vector_db):
        """
        Verify vector database contains all required documents.
        
        GenAI Risk: Missing documents cause retrieval gaps.
        Regular coverage checks ensure knowledge base completeness.
        """
        all_ids = vector_db.get_all_document_ids()

        required_documents = [
            "DOC001",  # Savings account
            "DOC002",  # Mortgage
            "DOC003",  # Wire transfer
            "DOC004",  # CD rates
            "DOC005",  # Credit card
        ]

        for required_id in required_documents:
            assert required_id in all_ids, \
                f"Required document {required_id} missing from database"

        print(f"\n✅ Knowledge base coverage validated")
        print(f"   Total documents: {len(all_ids)}")
        print(f"   Required coverage: {len(required_documents)}/{len(all_ids)}")

    def test_multi_topic_routing(self, rag_system):
        """
        Verify RAG correctly routes different topics to
        their respective documents.
        
        GenAI Risk: Topic confusion — mortgage query returns
        savings document. Cross-contamination of financial data.
        """
        routing_cases = [
            ("savings account APY rate", "DOC001"),
            ("mortgage home loan rate", "DOC002"),
            ("wire transfer fee cost", "DOC003"),
        ]

        for query, expected_doc_id in routing_cases:
            result = rag_system.answer(query)

            assert result["retrieval_success"] is True, \
                f"Should retrieve document for: {query}"
            assert expected_doc_id in result["source_ids"], \
                (
                    f"Wrong document for query: '{query}'\n"
                    f"Expected: {expected_doc_id}\n"
                    f"Got: {result['source_ids']}"
                )

        print(f"\n✅ Multi-topic routing validated")
        print(f"   All {len(routing_cases)} routing cases correct")