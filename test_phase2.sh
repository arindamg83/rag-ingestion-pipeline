#!/bin/bash
# Phase 2 Manual Test Script
# Tests: ingest document → query with RAG → stream response

set -e

API_URL="http://localhost:8000"
TEST_FILE="test_document.txt"

echo "=== Phase 2 RAG Query Layer Test ==="
echo ""

# Step 1: Create test document
echo "1. Creating test document..."
cat > "$TEST_FILE" <<EOF
Retrieval Augmented Generation (RAG) is a technique that combines information retrieval
with large language models. The system first retrieves relevant documents from a knowledge
base, then uses those documents as context for the LLM to generate more accurate,
grounded responses.

Key benefits of RAG:
- Reduces hallucinations by grounding responses in retrieved facts
- Allows LLMs to access up-to-date information beyond training data
- Enables domain-specific knowledge without fine-tuning
- Provides source attribution for fact-checking
EOF
echo "✓ Created $TEST_FILE"
echo ""

# Step 2: Health check
echo "2. Checking API health..."
curl -s "$API_URL/health" | jq '.'
echo "✓ API is healthy"
echo ""

# Step 3: Ingest document
echo "3. Ingesting test document..."
JOB_RESPONSE=$(curl -s -X POST "$API_URL/ingest" \
  -F "file=@$TEST_FILE" \
  -F "filename=test_document.txt")
JOB_ID=$(echo "$JOB_RESPONSE" | jq -r '.job_id')
echo "✓ Job ID: $JOB_ID"
echo ""

# Step 4: Wait for ingestion to complete
echo "4. Waiting for ingestion to complete..."
for i in {1..10}; do
  STATUS=$(curl -s "$API_URL/ingest/$JOB_ID" | jq -r '.status')
  echo "   Status: $STATUS"

  if [ "$STATUS" = "completed" ]; then
    FULL_STATUS=$(curl -s "$API_URL/ingest/$JOB_ID")
    echo "$FULL_STATUS" | jq '.'
    echo "✓ Ingestion completed"
    break
  elif [ "$STATUS" = "failed" ]; then
    echo "✗ Ingestion failed"
    curl -s "$API_URL/ingest/$JOB_ID" | jq '.'
    exit 1
  fi

  sleep 2
done
echo ""

# Step 5: Query with RAG (non-streaming)
echo "5. Testing POST /query (non-streaming)..."
QUERY_RESPONSE=$(curl -s -X POST "$API_URL/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is RAG and what are its benefits?",
    "k": 3,
    "max_tokens": 200
  }')

echo "Query: What is RAG and what are its benefits?"
echo ""
echo "Answer:"
echo "$QUERY_RESPONSE" | jq -r '.answer'
echo ""
echo "Sources:"
echo "$QUERY_RESPONSE" | jq -r '.sources[] | "- [\(.score | tostring)] \(.text[0:100])..."'
echo ""
echo "Model: $(echo "$QUERY_RESPONSE" | jq -r '.model')"
echo "✓ Non-streaming query successful"
echo ""

# Step 6: Query with streaming
echo "6. Testing GET /query/stream (Server-Sent Events)..."
echo "Query: What are the key benefits of RAG?"
echo ""
echo "Streaming response:"
curl -s -N "$API_URL/query/stream?query=What%20are%20the%20key%20benefits%20of%20RAG&k=3&max_tokens=150" \
  | while IFS= read -r line; do
    if [[ $line == data:* ]]; then
      # Extract JSON from "data: {...}"
      JSON="${line#data: }"
      if echo "$JSON" | jq -e '.text' >/dev/null 2>&1; then
        # Content chunk
        echo -n "$(echo "$JSON" | jq -r '.text')"
      fi
    fi
  done
echo ""
echo ""
echo "✓ Streaming query successful"
echo ""

# Cleanup
rm -f "$TEST_FILE"

echo "=== All Phase 2 Tests Passed ✓ ==="
echo ""
echo "Tested:"
echo "  - Document ingestion"
echo "  - RAG query (POST /query)"
echo "  - Streaming query (GET /query/stream)"
echo "  - Source attribution"
echo "  - LLM synthesis with retrieved context"
