"""Prometheus metrics. Each app gets its own registry so tests stay isolated."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
TOKEN_GAP_BUCKETS = (0.001, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        self.requests = Counter("llmgw_requests", "Completed requests", ["model", "backend", "status"], registry=r)
        self.routes = Counter("llmgw_routes", "Routing decisions", ["model", "reason"], registry=r)
        self.fallbacks = Counter("llmgw_fallbacks", "Requests retried on another backend", ["from_backend", "to_backend"], registry=r)
        self.rejected = Counter("llmgw_rejected", "Requests rejected before reaching a backend", ["reason"], registry=r)
        self.ttft = Histogram("llmgw_ttft_seconds", "Time to first token", ["backend"], buckets=LATENCY_BUCKETS, registry=r)
        self.itl = Histogram("llmgw_inter_token_seconds", "Gap between streamed chunks", ["backend"],
                             buckets=TOKEN_GAP_BUCKETS, registry=r)
        self.duration = Histogram("llmgw_request_seconds", "End-to-end request time", ["backend"],
                                  buckets=LATENCY_BUCKETS, registry=r)
        self.tokens = Counter("llmgw_tokens", "Tokens processed", ["backend", "kind"], registry=r)
        self.cost = Counter("llmgw_cost_usd", "Estimated cost from backend-reported usage", ["backend"], registry=r)
        self.inflight = Gauge("llmgw_inflight", "Requests in flight", ["backend"], registry=r)
        self.escalations = Counter("llmgw_escalations", "Escalation attempts to the commercial API",
                                   ["trigger", "outcome"], registry=r)
        self.escalation_spent = Gauge("llmgw_escalation_spent_usd", "Escalation spend (settled + reserved)",
                                      ["window"], registry=r)
        self.escalation_budget = Gauge("llmgw_escalation_budget_usd", "Escalation hard cap", ["window"], registry=r)
        self.circuit_open = Gauge("llmgw_circuit_open", "1 while the backend's circuit is open", ["backend"], registry=r)
