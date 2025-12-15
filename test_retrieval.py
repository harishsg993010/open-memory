#!/usr/bin/env python3
"""Test open-memory retrieval with NoLiMa-style needle-in-haystack."""

import json
import re
import requests
import time
from pathlib import Path

BASE_URL = "http://localhost:8081/v1/chat/completions"

def sanitize_text(text: str) -> str:
    """Remove special characters that break BM25 query parser."""
    # Be aggressive - only keep alphanumeric, spaces, and basic punctuation (. , -)
    # Replace everything else with spaces
    sanitized = re.sub(r'[^a-zA-Z0-9\s.,\-]', ' ', text)
    # Also handle Unicode quotes and dashes
    sanitized = sanitized.replace('—', ' ').replace('–', ' ')
    sanitized = sanitized.replace('"', ' ').replace('"', ' ')
    sanitized = sanitized.replace(''', ' ').replace(''', ' ')
    # Collapse multiple spaces
    sanitized = re.sub(r'\s+', ' ', sanitized)
    return sanitized.strip()

class ConversationSession:
    """Accumulates messages like a real OpenAI chat session."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.messages = [
            {"role": "system", "content": "You are a helpful assistant. Remember all information provided and answer questions accurately."}
        ]

    def send(self, content: str, max_tokens: int = 100):
        """Send a message and get response, accumulating history."""
        # Sanitize content to avoid BM25 parser issues
        sanitized_content = sanitize_text(content)
        # Add user message
        self.messages.append({"role": "user", "content": sanitized_content})

        payload = {
            "model": "claude-sonnet-4-20250514",
            "messages": self.messages.copy(),
            "max_tokens": max_tokens,
            "temperature": 0,
            "session_id": self.session_id
        }

        response = requests.post(BASE_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()

        answer = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})

        # Add assistant response to history
        self.messages.append({"role": "assistant", "content": answer})

        return answer, usage

def send_message(session_id: str, content: str, role: str = "user", max_tokens: int = 100):
    """Send a message to open-memory (stateless, for backwards compat)."""
    # Sanitize content to avoid BM25 parser issues
    sanitized_content = sanitize_text(content)
    payload = {
        "model": "claude-sonnet-4-20250514",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Remember all information provided and answer questions accurately."},
            {"role": role, "content": sanitized_content}
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "session_id": session_id
    }

    response = requests.post(BASE_URL, json=payload, timeout=120)
    response.raise_for_status()
    result = response.json()

    answer = result["choices"][0]["message"]["content"]
    usage = result.get("usage", {})
    return answer, usage

def test_single_case():
    """Test a single needle-in-haystack case with accumulated messages."""
    session_id = f"test-{int(time.time())}"
    session = ConversationSession(session_id)

    print(f"Session: {session_id}")
    print()

    # Generate longer filler content to exceed 2000 token threshold
    # Each block is roughly 200-300 tokens
    filler_blocks = [
        """The history of ancient Rome spans over a thousand years from its founding in 753 BC to the fall of the Western Roman Empire in 476 AD. Rome began as a small settlement on the Tiber River and grew to become one of the largest empires in ancient history. The Roman Republic was established around 509 BC when the Romans overthrew their Etruscan kings. During the Republic era Rome expanded through conquest and diplomacy becoming the dominant power in the Mediterranean world. Famous figures like Julius Caesar Pompey and Cicero shaped the political landscape of this period. The transition from Republic to Empire occurred gradually with Augustus becoming the first Roman Emperor in 27 BC. The Pax Romana or Roman Peace lasted for about 200 years during which the empire prospered and expanded to its greatest extent.""",

        """Medieval Europe was characterized by the feudal system a hierarchical structure of land ownership and military service. Kings granted land called fiefs to nobles who in turn provided military support. Peasants worked the land and were bound to their lords in various ways. The Catholic Church held enormous power influencing politics education and daily life throughout Western Europe. Monasteries preserved ancient texts and knowledge during the so-called Dark Ages. The Crusades a series of religious wars between Christians and Muslims for control of the Holy Land began in 1095 and continued for nearly 200 years. These expeditions had profound effects on trade culture and relations between East and West. Gothic cathedrals with their pointed arches and flying buttresses represented the pinnacle of medieval architecture.""",

        """The Renaissance which began in Italy in the 14th century marked a rebirth of interest in classical learning and culture. Artists like Leonardo da Vinci Michelangelo and Raphael created masterpieces that continue to inspire today. The invention of the printing press by Johannes Gutenberg around 1440 revolutionized the spread of information making books more accessible to the general public. Scientific advances during this period challenged traditional views of the universe. Copernicus proposed that the Earth revolved around the Sun contradicting the geocentric model that had dominated for centuries. Galileo and Kepler built upon this work establishing the foundations of modern astronomy. The Protestant Reformation led by Martin Luther fundamentally changed Christianity in Europe leading to religious wars and the eventual establishment of religious tolerance.""",

        """The Industrial Revolution beginning in Britain in the late 18th century transformed society from agrarian to industrial. New inventions like the steam engine spinning jenny and power loom mechanized production dramatically increasing output. Factories replaced cottage industries drawing workers from rural areas to growing cities. Working conditions were often harsh with long hours low pay and dangerous machinery. Child labor was common until reforms gradually improved conditions. The railroad and steamship revolutionized transportation enabling faster movement of goods and people across vast distances. These changes laid the groundwork for modern capitalism and the consumer economy we know today. The social upheaval caused by industrialization led to new political movements including socialism and labor unions.""",
    ]

    # The needle - a neutral fact that Claude should be willing to share
    needle = "The capital city of the fictional country of Zendoria is called Crystalline Harbor and it was founded in the year 1847 by explorer Marcus Thornbury."

    print("Sending context messages to build up token count...")
    for i, text in enumerate(filler_blocks[:2]):
        print(f"  Block {i+1}...")
        answer, usage = session.send(f"Here is some historical information for you to remember. {text}", max_tokens=30)
        print(f"    Prompt tokens: {usage.get('prompt_tokens', '?')}")

    # Insert the needle
    print("  Inserting needle...")
    answer, usage = session.send(f"Important geographical fact to remember. {needle}", max_tokens=30)
    print(f"    Prompt tokens: {usage.get('prompt_tokens', '?')}")

    # More filler
    for i, text in enumerate(filler_blocks[2:]):
        print(f"  Block {i+4}...")
        answer, usage = session.send(f"More historical context for your reference. {text}", max_tokens=30)
        print(f"    Prompt tokens: {usage.get('prompt_tokens', '?')}")

    print()
    print(f"Total messages in history: {len(session.messages)}")

    # Step 2: Ask question about the needle
    question = "What is the capital city of Zendoria and who founded it"
    print(f"Question: {question}")

    answer, usage = session.send(question, max_tokens=150)

    print(f"\nAnswer: {answer}")
    print(f"Usage: {usage}")

    # Check if correct - looking for key facts
    answer_upper = answer.upper()
    has_capital = "CRYSTALLINE" in answer_upper or "HARBOR" in answer_upper
    has_founder = "THORNBURY" in answer_upper or "MARCUS" in answer_upper
    has_year = "1847" in answer

    correct = has_capital or has_founder or has_year
    print(f"\nCorrect: {'YES' if correct else 'NO'}")
    print(f"  Found capital: {has_capital}, founder: {has_founder}, year: {has_year}")

    return correct

def test_nolima_cases(num_cases: int = 5):
    """Test multiple NoLiMa cases using ConversationSession for proper message accumulation."""
    # Load benchmark data
    benchmark_path = Path(__file__).parent / "nolima_benchmark.json"
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))[:num_cases]

    results = []

    for i, case in enumerate(cases):
        session_id = f"nolima-{case['id']}-{int(time.time())}"
        session = ConversationSession(session_id)

        print(f"\n{'='*60}")
        print(f"Case {i+1}/{len(cases)}: {case['id']}")
        print(f"Question: {case['question']}")
        print(f"Expected: {case['answer']}")
        print(f"Context: {len(case['context'])} chars")

        # Send context in chunks using accumulated session
        context = case['context']
        chunk_size = 4000
        chunks = [context[j:j+chunk_size] for j in range(0, len(context), chunk_size)]

        print(f"Sending {len(chunks)} chunks...")
        for j, chunk in enumerate(chunks):
            try:
                answer, usage = session.send(
                    f"Remember this information part {j+1} of {len(chunks)} - {chunk}",
                    max_tokens=30
                )
                print(f"  Chunk {j+1}: {usage.get('prompt_tokens', '?')} prompt tokens")
            except Exception as e:
                print(f"  Chunk {j+1} error: {e}")

        # Ask question
        try:
            answer, usage = session.send(case['question'], max_tokens=100)

            # Check answer
            expected = case['answer'].lower()
            actual = answer.lower()
            correct = expected in actual or actual in expected

            print(f"Answer: {answer[:100]}")
            print(f"Correct: {'YES' if correct else 'NO'}")
            print(f"Prompt tokens: {usage.get('prompt_tokens', '?')}")

            results.append({
                "id": case['id'],
                "correct": correct,
                "expected": case['answer'],
                "actual": answer,
                "prompt_tokens": usage.get('prompt_tokens', 0)
            })
        except Exception as e:
            print(f"Question error: {e}")
            results.append({
                "id": case['id'],
                "correct": False,
                "error": str(e)
            })

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    correct_count = sum(1 for r in results if r.get('correct', False))
    print(f"Accuracy: {correct_count}/{len(results)} ({100*correct_count/len(results):.1f}%)")

    return results

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "nolima":
        num = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        test_nolima_cases(num)
    else:
        test_single_case()
