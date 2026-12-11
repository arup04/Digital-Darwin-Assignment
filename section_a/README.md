## Verification policy

The verifier uses MCP to fetch the case, registered applicant, applicant history,
and product document requirements. The model can request the first three records
together with `case_get_context` and obtain the requirements via either
`required_docs` or `product_get`. Python checks
each tool's arguments against the current case or its retrieved identifiers.
The verifier passes structured evidence to the same deterministic rule engine
used by the `evaluate_case` MCP tool. It sends the model receipt messages with
no document text or personal fields. The document store's Boolean Aadhaar flag
is used directly for K07.

- K01 reads required types from the product record.
- K02 includes a previous rejection at exactly 60 days and excludes the current
  case and future rejections. K03 applies once any address proof is more than
  90 days old. Date-only evidence uses calendar days relative to the reference
  date. Timestamp evidence uses elapsed time. Naive timestamps use IST. The
  verifier uses the current time in IST when `as_of` is omitted.
- K04 compares dates of birth present across documents. The registered
  applicant's DOB is outside that comparison.
- K05 uses the assignment dataset's `PL` code for personal loans. The schema
  has no separate product category. Any salary slip below three times EMI
  triggers K05. Equality passes. A missing required salary slip triggers K01.
- K06 takes the minimum RapidFuzz ratio across the registered name and extracted
  document names after Unicode, case, and whitespace normalization. A score of
  exactly 0.85 passes.
- K07 uses the pre-redaction detection flag from the document store.

With complete evidence, the engine returns every applicable code. Any K04–K07
code produces a rejection. Otherwise K01–K03 produce an escalation. Missing
fields required to evaluate a rule, such as an address proof's issue date, cause
the verifier to raise a sanitized evidence error for case-level handling.
