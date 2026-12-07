import logging
import os
from collections.abc import AsyncGenerator
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai-engineer-45")

app = FastAPI(title="AI Engineer 45 - Day 1 & 2")

MODEL_NAME = os.getenv("OPENAI_MODEL", "meta/muse-spark-1.3-contributor")

# AsyncOpenAI automatically reads OPENAI_API_KEY and OPENAI_BASE_URL from env
client = AsyncOpenAI(
    timeout=30.0,
    max_retries=2,
)


# --- Pydantic Schemas ---

class WorkExperience(BaseModel):
    company: str = Field(..., description="Employer or organization name")
    role: str = Field(..., description="Job title held")
    duration_months: int = Field(..., ge=0, description="Approximate duration in months")


class ParsedResume(BaseModel):
    name: str = Field(..., description="Candidate's full name")
    seniority: Literal["junior", "mid", "senior", "staff"] = Field(
        ..., description="Inferred engineering seniority level"
    )
    skills: list[str] = Field(..., description="Technical skills, languages, and frameworks")
    experience: list[WorkExperience] = Field(
        default_factory=list, description="Chronological work experience entries"
    )


class ResumeRequest(BaseModel):
    raw_text: str = Field(..., min_length=10, description="Raw unstructured resume text")


class PitchRequest(BaseModel):
    resume: ParsedResume
    job_description: str = Field(..., min_length=10, description="Target role description")


# --- Endpoints ---

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/parse-resume", response_model=ParsedResume)
async def parse_resume(payload: ResumeRequest) -> ParsedResume:
    try:
        completion = await client.beta.chat.completions.parse(
            model=MODEL_NAME,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": "Extract structured candidate data accurately from the resume text.",
                },
                {"role": "user", "content": payload.raw_text},
            ],
            response_format=ParsedResume,
            extra_body={"provider": {"require_parameters": True}},
        )
    except APITimeoutError as exc:
        raise HTTPException(status_code=504, detail="Upstream LLM request timed out") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=503, detail="Unable to reach OpenRouter") from exc
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"OpenRouter error: {exc.status_code}") from exc

    if completion.usage:
        logger.info(
            "parse-resume tokens | prompt=%d completion=%d total=%d",
            completion.usage.prompt_tokens,
            completion.usage.completion_tokens,
            completion.usage.total_tokens,
        )

    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise HTTPException(status_code=422, detail="Model refused or failed to match schema")

    return parsed


@app.post("/tailor-pitch")
async def tailor_pitch(payload: PitchRequest) -> StreamingResponse:
    async def token_stream() -> AsyncGenerator[str, None]:
        stream = await client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.7,
            stream=True,
            messages=[
                {
                    "role": "system",
                    "content": "Write a crisp, high-impact 3-sentence intro pitch tailored to the job description.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Candidate: {payload.resume.model_dump_json()}\n\n"
                        f"Target Job: {payload.job_description}"
                    ),
                },
            ],
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {delta}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(token_stream(), media_type="text/event-stream")