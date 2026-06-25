"""
Week 7: Cost Optimization & Feedback Loop Starter Template

Implement three systems:
1. CostAnalyzer - analyze and track query costs
2. OptimizationStrategy - optimize costs through caching, model selection, etc.
3. FeedbackLoop - collect and validate user corrections
"""

import json
import logging
import math
import re
import statistics
from collections import Counter
from typing import Dict, List, Any
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# TASK 1: Implement CostAnalyzer
# ============================================================================


class CostAnalyzer:
    """Analyze and track query costs by component."""

    COST_FIELDS = ("retrieval_cost", "llm_cost", "tool_cost", "error_cost")

    def __init__(self):
        """Initialize cost analyzer.

        TODO: Initialize empty query history list
        """
        self.query_history = []

    def record_query(self, query: Dict[str, Any]):
        """Record a query and its cost breakdown.

        TODO: Store query dict with fields:
        - query_text: the user's question
        - retrieval_cost: cost of retrieving documents
        - llm_cost: cost of LLM inference
        - tool_cost: cost of tool calls
        - error_cost: cost of retries/errors
        - total_cost: sum of above
        - timestamp: when query was run (use a timezone-aware UTC ISO timestamp)
        """
        if not isinstance(query, dict):
            raise TypeError("query must be a dictionary")

        query_text = str(query.get("query_text", "")).strip()
        if not query_text:
            raise ValueError("query_text is required")

        entry = dict(query)
        entry["query_text"] = query_text
        for field in self.COST_FIELDS:
            value = query.get(field, 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field} must be numeric")
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be a finite, non-negative value")
            entry[field] = value

        entry["total_cost"] = round(
            math.fsum(entry[field] for field in self.COST_FIELDS), 10
        )
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        self.query_history.append(entry)
        return dict(entry)

    def get_cost_breakdown(self) -> Dict[str, Any]:
        """Get breakdown of costs by component.

        TODO: Calculate totals for all queries:
        - retrieval_total
        - llm_total
        - tool_total
        - error_total
        - total_daily (sum of all)
        - query_count

        Return dict with these totals
        """
        breakdown = {
            "retrieval_total": math.fsum(
                query["retrieval_cost"] for query in self.query_history
            ),
            "llm_total": math.fsum(
                query["llm_cost"] for query in self.query_history
            ),
            "tool_total": math.fsum(
                query["tool_cost"] for query in self.query_history
            ),
            "error_total": math.fsum(
                query["error_cost"] for query in self.query_history
            ),
            "query_count": len(self.query_history),
        }
        breakdown["total_daily"] = round(
            math.fsum(
                breakdown[field]
                for field in (
                    "retrieval_total",
                    "llm_total",
                    "tool_total",
                    "error_total",
                )
            ),
            10,
        )
        return breakdown

    def identify_cost_spikes(self) -> List[Dict]:
        """Identify unusually expensive queries.

        TODO: Find statistical outliers:
        1. Calculate mean and standard deviation of query costs
        2. Find queries > mean + 2*stdev
        3. Return list of spike queries with details
        """
        costs = [query["total_cost"] for query in self.query_history]
        if len(costs) < 2:
            return []

        mean_cost = statistics.mean(costs)
        standard_deviation = statistics.pstdev(costs)
        if standard_deviation == 0:
            return []

        threshold = mean_cost + (2 * standard_deviation)
        spikes = []
        for query in self.query_history:
            if query["total_cost"] > threshold:
                spike = dict(query)
                spike.update(
                    {
                        "mean_cost": mean_cost,
                        "standard_deviation": standard_deviation,
                        "spike_threshold": threshold,
                        "amount_above_threshold": query["total_cost"] - threshold,
                    }
                )
                spikes.append(spike)
        return spikes


# ============================================================================
# TASK 2: Implement OptimizationStrategy
# ============================================================================


class OptimizationStrategy:
    """Optimize agent costs through multiple strategies."""

    SAVINGS_ESTIMATES = {
        "caching": 25.0,
        "retrieval_optimization": 20.0,
        "model_selection": 30.0,
        "response_compression": 10.0,
    }
    COMPLEXITY_TERMS = {
        "analyze",
        "compare",
        "contrast",
        "design",
        "evaluate",
        "explain why",
        "recommend",
        "synthesize",
    }
    MAX_RETRIEVAL_DOCUMENTS = 3
    MAX_RESPONSE_SENTENCES = 3

    def __init__(self):
        """Initialize optimization strategy.

        TODO: Initialize cache and strategy tracking
        """
        self.cache = {}  # {query: response}
        self.strategies_applied = []

    def _track_strategy(self, strategy: str):
        """Track a strategy once while preserving application order."""
        if strategy not in self.strategies_applied:
            self.strategies_applied.append(strategy)

    def apply_caching(self, query: str, response: str) -> tuple:
        """Cache query responses.

        TODO: Implement caching
        1. If query in cache, return (True, cached_response)
        2. Otherwise, store in cache and return (False, response)

        Args:
            query: user's question
            response: LLM's answer

        Returns:
            (is_cached_hit, response)
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        self._track_strategy("caching")
        if query in self.cache:
            return (True, self.cache[query])

        self.cache[query] = response
        return (False, response)

    def optimize_retrieval_count(self, num_docs: int) -> int:
        """Reduce number of documents retrieved.

        TODO: Reduce count intelligently
        - Input 15 docs → output 3 docs (top-k)
        - Reduces token cost

        Args:
            num_docs: original document count

        Returns:
            optimized document count
        """
        if isinstance(num_docs, bool) or not isinstance(num_docs, int):
            raise TypeError("num_docs must be an integer")
        if num_docs < 0:
            raise ValueError("num_docs cannot be negative")

        optimized_count = min(num_docs, self.MAX_RETRIEVAL_DOCUMENTS)
        if optimized_count < num_docs:
            self._track_strategy("retrieval_optimization")
        return optimized_count

    def select_model_by_complexity(self, query: str) -> str:
        """Choose cheaper model for simple queries.

        TODO: Analyze query complexity
        - Simple queries ("What is X?") → gemini-1.5-flash (cheaper, faster)
        - Complex queries ("Analyze...", "Compare...", "Design...") → gemini-2.5-pro

        Args:
            query: user's question

        Returns:
            model name to use
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        normalized_query = " ".join(query.lower().split())
        is_complex = any(term in normalized_query for term in self.COMPLEXITY_TERMS)
        if is_complex:
            return "gemini-2.5-pro"

        self._track_strategy("model_selection")
        return "gemini-1.5-flash"

    def enable_response_compression(self, response: str) -> str:
        """Compress long responses while keeping essential info.

        TODO: Reduce response length
        1. Split into sentences
        2. Keep only first N essential sentences
        3. Return compressed response

        Args:
            response: original response

        Returns:
            compressed response
        """
        if not isinstance(response, str):
            raise TypeError("response must be a string")

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", response.strip())
            if sentence.strip()
        ]
        if len(sentences) <= self.MAX_RESPONSE_SENTENCES:
            return response

        self._track_strategy("response_compression")
        return " ".join(sentences[: self.MAX_RESPONSE_SENTENCES])

    def get_optimization_impact(self) -> Dict[str, Any]:
        """Estimate cost savings from applied optimizations.

        TODO: Return impact analysis:
        - total_savings_pct: estimated % cost reduction
        - strategies_applied: list of which strategies used
        - breakdown: savings estimate per strategy
        """
        breakdown = {
            strategy: self.SAVINGS_ESTIMATES[strategy]
            for strategy in self.strategies_applied
        }
        return {
            "total_savings_pct": min(sum(breakdown.values()), 100.0),
            "strategies_applied": list(self.strategies_applied),
            "breakdown": breakdown,
        }


# ============================================================================
# TASK 3: Implement FeedbackLoop
# ============================================================================


class FeedbackLoop:
    """Collect and validate user corrections for continuous improvement."""

    def __init__(self):
        """Initialize feedback loop.

        TODO: Initialize corrections list and validation rules
        """
        self.corrections = []
        # Authority hierarchy for role-based validation
        self.authority = {
            "engineer": 1,
            "hr": 2,
            "finance": 2,
            "manager": 3,
            "executive": 4,
        }

    @staticmethod
    def _classify_error(original_query: str) -> str:
        """Assign a stable, coarse category for feedback reporting."""
        query = original_query.lower()
        categories = (
            ("access-control", ("access", "permission", "salary", "ssn", "restricted")),
            ("expense", ("expense", "reimbursement", "approval limit", "budget")),
            ("employee", ("employee", "manager", "department", "reports to")),
            ("policy", ("policy", "travel", "pto", "leave", "remote work")),
        )
        for category, terms in categories:
            if any(term in query for term in terms):
                return category
        return "general"

    def submit_correction(
        self,
        original_query: str,
        original_answer: str,
        corrected_answer: str,
        user_role: str,
    ) -> Dict[str, Any]:
        """Submit a correction to the agent's answer.

        TODO: Validate and store correction
        1. Check user_role has sufficient authority
        2. Check corrected_answer is detailed enough (longer than original)
        3. Store in corrections list
        4. Return acceptance status

        Args:
            original_query: the question
            original_answer: agent's incorrect answer
            corrected_answer: user's correction
            user_role: user's role (for authority check)

        Returns:
            {"accepted": True/False, "reason": "..."}
        """
        role = (user_role or "").strip().lower()
        if role not in self.authority:
            return {"accepted": False, "reason": "Unknown user role"}

        original_query = (original_query or "").strip()
        original_answer = (original_answer or "").strip()
        corrected_answer = (corrected_answer or "").strip()
        if not original_query or not original_answer or not corrected_answer:
            return {
                "accepted": False,
                "reason": "Query and both answers must be non-empty",
            }
        if corrected_answer == original_answer:
            return {"accepted": False, "reason": "Correction must change the answer"}
        if len(corrected_answer) <= len(original_answer):
            return {
                "accepted": False,
                "reason": "Correction must be more detailed than the original",
            }

        correction = {
            "original_query": original_query,
            "original_answer": original_answer,
            "corrected_answer": corrected_answer,
            "user_role": role,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error_pattern": self._classify_error(original_query),
            "validated": False,
        }
        self.corrections.append(correction)
        return {
            "accepted": True,
            "reason": "Correction collected for validation",
            "index": len(self.corrections) - 1,
        }

    def validate_correction(self, index: int) -> bool:
        """Validate a stored correction is accurate.

        TODO: Check correction quality:
        1. User role has sufficient authority (manager+, i.e. level 3 or above)
        2. Correction is more detailed than original
        3. Correction makes sense

        Args:
            index: index into corrections list

        Returns:
            True if correction is valid, False otherwise
        """
        if isinstance(index, bool) or not isinstance(index, int):
            return False
        if index < 0 or index >= len(self.corrections):
            return False

        correction = self.corrections[index]
        role_is_authorized = self.authority.get(correction["user_role"], 0) >= 3
        corrected_answer = correction["corrected_answer"].strip()
        original_answer = correction["original_answer"].strip()
        is_detailed = len(corrected_answer) > len(original_answer)
        is_meaningful = (
            corrected_answer != original_answer
            and len(corrected_answer) >= 10
            and any(character.isalpha() for character in corrected_answer)
        )
        correction["validated"] = role_is_authorized and is_detailed and is_meaningful
        return correction["validated"]

    def get_feedback_metrics(self) -> Dict[str, Any]:
        """Compute metrics on feedback quality.

        TODO: Calculate:
        - total_corrections: number of corrections received
        - validation_rate: % of corrections that are valid
        - avg_correction_length: average length of corrections
        - top_error_patterns: most common mistakes corrected

        Returns:
            dict with feedback metrics
        """
        total_corrections = len(self.corrections)
        if total_corrections == 0:
            return {
                "total_corrections": 0,
                "validation_rate": 0.0,
                "avg_correction_length": 0.0,
                "top_error_patterns": [],
            }

        valid_count = sum(
            1 for index in range(total_corrections) if self.validate_correction(index)
        )
        pattern_counts = Counter(
            correction["error_pattern"] for correction in self.corrections
        )
        return {
            "total_corrections": total_corrections,
            "validation_rate": (valid_count / total_corrections) * 100,
            "avg_correction_length": sum(
                len(correction["corrected_answer"])
                for correction in self.corrections
            )
            / total_corrections,
            "top_error_patterns": [
                {"pattern": pattern, "count": count}
                for pattern, count in sorted(
                    pattern_counts.items(), key=lambda item: (-item[1], item[0])
                )
            ],
        }


if __name__ == "__main__":
    # Basic structure is provided below. Add your own test cases to verify your implementation.
    # Run with: python3 cost_optimization_starter.py

    # Test CostAnalyzer
    print("Testing CostAnalyzer...")
    analyzer = CostAnalyzer()
    assert analyzer.get_cost_breakdown()["query_count"] == 0

    original_query = {
        "query_text": "What is the travel policy?",
        "retrieval_cost": 0.01,
        "llm_cost": 0.02,
        "tool_cost": 0.005,
        "error_cost": 0.0,
    }
    recorded_query = analyzer.record_query(original_query)
    assert "total_cost" not in original_query, "record_query should not mutate input"
    assert math.isclose(recorded_query["total_cost"], 0.035)

    for index in range(9):
        analyzer.record_query(
            {
                "query_text": f"Normal query {index + 1}",
                "retrieval_cost": 0.01,
                "llm_cost": 0.02,
                "tool_cost": 0.005,
                "error_cost": 0.0,
            }
        )
    analyzer.record_query(
        {
            "query_text": "Unexpectedly expensive query",
            "retrieval_cost": 1.0,
            "llm_cost": 2.0,
            "tool_cost": 0.5,
            "error_cost": 0.5,
        }
    )
    breakdown = analyzer.get_cost_breakdown()
    spikes = analyzer.identify_cost_spikes()
    assert breakdown["query_count"] == 11
    assert len(spikes) == 1
    assert spikes[0]["query_text"] == "Unexpectedly expensive query"
    print(json.dumps(breakdown, indent=2))
    print(f"Cost spike: {spikes[0]['query_text']} (${spikes[0]['total_cost']:.3f})")

    try:
        analyzer.record_query({"query_text": "Invalid", "llm_cost": -1})
        raise AssertionError("Negative cost should be rejected")
    except ValueError:
        pass

    # Test OptimizationStrategy
    print("\nTesting OptimizationStrategy...")
    optimizer = OptimizationStrategy()
    cache_miss = optimizer.apply_caching("What is PTO?", "PTO policy response")
    cache_hit = optimizer.apply_caching("What is PTO?", "Replacement response")
    assert cache_miss == (False, "PTO policy response")
    assert cache_hit == (True, "PTO policy response")
    assert optimizer.optimize_retrieval_count(15) == 3
    assert optimizer.optimize_retrieval_count(2) == 2
    assert optimizer.optimize_retrieval_count(0) == 0
    assert optimizer.select_model_by_complexity("What is PTO?") == "gemini-1.5-flash"
    assert (
        optimizer.select_model_by_complexity("COMPARE the travel policies")
        == "gemini-2.5-pro"
    )
    short_response = "First point. Second point."
    long_response = "First point. Second point. Third point. Fourth point."
    assert optimizer.enable_response_compression(short_response) == short_response
    assert optimizer.enable_response_compression(long_response).endswith("Third point.")
    impact = optimizer.get_optimization_impact()
    assert len(impact["strategies_applied"]) == len(set(impact["strategies_applied"]))
    assert 0 < impact["total_savings_pct"] <= 100
    print(f"Cache miss: {cache_miss[0]}; cache hit: {cache_hit[0]}")
    print("Retrieval documents: 15 -> 3")
    print(json.dumps(impact, indent=2))

    # Test FeedbackLoop
    print("\nTesting FeedbackLoop...")
    feedback = FeedbackLoop()
    assert feedback.get_feedback_metrics()["total_corrections"] == 0
    manager_result = feedback.submit_correction(
        "What is the travel policy for long flights?",
        "No special policy.",
        "Business class is permitted for flights over eight hours with manager approval.",
        "manager",
    )
    engineer_result = feedback.submit_correction(
        "What is the expense approval limit?",
        "The limit is unknown.",
        "The documented engineer expense approval limit is $1,000 per request.",
        "engineer",
    )
    rejected_result = feedback.submit_correction(
        "What is the PTO policy?",
        "Employees receive PTO.",
        "PTO",
        "unknown-role",
    )
    assert manager_result["accepted"]
    assert engineer_result["accepted"]
    assert not rejected_result["accepted"]
    assert feedback.validate_correction(manager_result["index"])
    assert not feedback.validate_correction(engineer_result["index"])
    assert not feedback.validate_correction(999)
    feedback_metrics = feedback.get_feedback_metrics()
    assert feedback_metrics["total_corrections"] == 2
    assert math.isclose(feedback_metrics["validation_rate"], 50.0)
    print(f"Manager correction accepted: {manager_result['accepted']}")
    print(f"Unknown-role correction accepted: {rejected_result['accepted']}")
    print(json.dumps(feedback_metrics, indent=2))

    print("\nAll Week 7 tests passed.")
