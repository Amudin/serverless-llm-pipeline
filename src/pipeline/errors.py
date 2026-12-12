# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

"""Step Functions reports a Lambda exception's class name as the error name,
so the Retry and Catch blocks in pipeline.asl.json match on these names."""


class PipelineError(Exception):
    pass


class ValidationError(PipelineError):
    pass


class LLMError(PipelineError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTransientError(LLMError):
    pass


class LLMOutputError(LLMError):
    pass
