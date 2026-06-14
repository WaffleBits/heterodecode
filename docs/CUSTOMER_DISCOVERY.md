# Customer Discovery

## Target Interviews

Interview approximately 30 people across inference-serving startups, GPU cloud
providers, private-LLM operators, coding-agent companies, long-context RAG
platforms, defense AI integrators, and edge-server vendors.

## Script

Ask for a recent concrete workload:

1. Which model sizes, context lengths, and batch sizes dominate?
2. Is TTFT, inter-token latency, throughput, cost, or power the binding limit?
3. What share of cost comes from GPU compute, memory capacity, and idle headroom?
4. Is KV quantization in production? What quality loss is acceptable?
5. How often is long context actually attended to?
6. Would a PCIe coprocessor be deployable?
7. What runtime and observability integration is mandatory?
8. What evidence would justify a pilot?

Do not ask whether someone likes the chip idea. Record current behavior,
constraints, budgets, failed alternatives, and procurement requirements.

## Evidence Table

For each interview record role, company category, workload, pain severity,
current workaround, quantified impact, deployment constraint, next introduction,
and whether the person approved attribution. Do not commit private contact
details or confidential statements to a public repository.

