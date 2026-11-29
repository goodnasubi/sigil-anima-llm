"""System One request validation, backend adapters, and response normalization."""

import asyncio
import math
import re

import httpx

from .contract import json_text, parse_json

SYSTEM_ONE = "anima-systemone"
TYPESAFE_MODEL = "jev-1.13.0"


class ClassificationError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def require(condition, status, message):
    if not condition:
        code = {400: "invalid_parameter", 422: "invalid_schema", 500: "inference_failed"}[status]
        raise ClassificationError(status, code, message)


def bounded_text(value, maximum):
    return isinstance(value, str) and 1 <= len(value) <= maximum


def validate_questions(request):
    require(isinstance(request, dict), 422, "request must be an object")
    require(isinstance(request.get("state"), str), 422, "state must be a string")
    require(bounded_text(request["state"], 32768), 400, "state length is out of range")
    require(isinstance(request.get("model", SYSTEM_ONE), str), 422, "model must be a string")
    require(bool(request.get("model", SYSTEM_ONE)), 400, "model must not be empty")
    questions = request.get("questions")
    require(isinstance(questions, dict), 422, "questions must be an object")
    require(1 <= len(questions) <= 50, 400, "question count is out of range")
    for question in questions.values():
        require(isinstance(question, dict), 422, "question must be an object")
        kind = question.get("type")
        require(kind in ("noul", "choice", "score"), 422, "unknown question type")
        if kind == "noul" and "description" in question:
            require(bounded_text(question["description"], 500), 400, "invalid description")
        if kind == "choice":
            criteria = question.get("criteria")
            require(isinstance(criteria, dict), 422, "choice criteria must be an object")
            require(2 <= len(criteria) <= 20, 400, "choice count is out of range")
            require(all(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key)
                        and bounded_text(value, 500) for key, value in criteria.items()),
                    400, "invalid choice criteria")
        if kind == "score":
            scale = question.get("scale")
            require(isinstance(scale, dict) and type(scale.get("min")) is int
                    and type(scale.get("max")) is int, 422, "scale requires integer bounds")
            require(scale["min"] < scale["max"], 400, "scale bounds must increase")
            if "criteria" in question:
                require(isinstance(question["criteria"], dict)
                        and all(isinstance(value, str) for value in question["criteria"].values()),
                        422, "score criteria must map scores to strings")
    return questions


def unit_number(value):
    return type(value) in (int, float) and 0 <= value <= 1


def normalize(payload, questions, model):
    answers = payload["answers"]
    require(isinstance(answers, dict) and answers.keys() == questions.keys(),
            500, "answer IDs do not match question IDs")
    normalized = {}
    for key, question in questions.items():
        answer = answers[key]
        kind = question["type"]
        probabilities = answer.get("probabilities")
        if kind == "noul":
            if probabilities is None:
                probabilities = {label: answer.get(label) for label in ("yes", "no")}
            labels = {"yes", "no"}
        elif kind == "choice":
            labels = question["criteria"].keys()
        else:
            scale = question["scale"]
            require(isinstance(probabilities, dict) and
                    len(probabilities) == scale["max"] - scale["min"] + 1,
                    500, "incomplete score distribution")
            labels = {str(value) for value in range(scale["min"], scale["max"] + 1)}
        require(isinstance(probabilities, dict) and probabilities.keys() == labels
                and all(unit_number(value) for value in probabilities.values())
                and math.isclose(math.fsum(probabilities.values()), 1, abs_tol=0.001),
                500, "invalid probability distribution")
        confidence = answer.get("confidence")
        require(unit_number(confidence), 500, "invalid confidence")
        result = {"probabilities": probabilities, "confidence": confidence}
        if kind == "score":
            score = answer.get("score")
            expected = math.fsum(int(label) * value for label, value in probabilities.items())
            require(type(score) in (int, float) and scale["min"] <= score <= scale["max"]
                    and math.isclose(score, expected, rel_tol=0, abs_tol=0.001),
                    500, "invalid expected score")
            result["score"] = score
        normalized[key] = result
    return {"model": model, "answers": normalized}


class TypeSafe:
    model = TYPESAFE_MODEL

    def __init__(self, token, transport=None):
        self.token = token
        self.transport = transport

    async def classify(self, request):
        questions = {}
        # Internal IDs avoid collisions with caller IDs when adding evidence questions.
        for index, (key, question) in enumerate(request["questions"].items()):
            internal_id = str(index)
            kind = question["type"]
            if kind == "noul":
                proposition = question.get("description", key or "Does the proposition in the state hold?")
                questions[internal_id] = {"type": kind, "instructions": proposition}
                questions["confidence_" + internal_id] = {
                    "type": "noul",
                    "instructions": (
                        "Does the state contain sufficient evidence to answer this question "
                        f"reliably? The question to assess is: {proposition}"
                    ),
                }
            elif kind == "choice":
                questions[internal_id] = {"type": kind, "instructions": key,
                                          "criteria": question["criteria"]}
            else:
                low, high = (question["scale"][field] for field in ("min", "max"))
                require(high - low + 1 <= 255, 500, "score exceeds TypeSafe rubric capacity")
                criteria = question.get("criteria", {})
                levels = {str(score): criteria.get(str(score), f"Rating {score}")
                          for score in range(low, high + 1)}
                if len(levels) <= 10:
                    questions[internal_id] = {"type": kind, "instructions": key,
                                              "criteria": list(levels.values())}
                else:
                    questions[internal_id] = {"type": "choice", "instructions": key,
                                              "criteria": levels}

        async with httpx.AsyncClient(transport=self.transport, timeout=None) as client:
            response = await client.post(
                "https://api.typesafe.ai/v1/systemone",
                headers={"Authorization": f"Bearer {self.token}"},
                json={"model": self.model, "state": request["state"], "questions": questions},
            )
            if response.status_code in (400, 422):
                code = "invalid_parameter" if response.status_code == 400 else "invalid_schema"
                raise ClassificationError(response.status_code, code, "TypeSafe rejected the request")
            response.raise_for_status()
            upstream = parse_json(response.text)["answers"]

        answers = {}
        for index, (key, question) in enumerate(request["questions"].items()):
            internal_id = str(index)
            answer = upstream[internal_id]
            if question["type"] == "noul" and "noul" in answer:
                yes = answer["noul"]
                require(unit_number(yes), 500, "invalid TypeSafe Noul probability")
                answer = {"yes": yes, "no": 1 - yes,
                          "confidence": upstream["confidence_" + internal_id]["noul"]}
            if question["type"] == "score":
                if questions[internal_id]["type"] == "score":
                    low = question["scale"]["min"]
                    probabilities = {str(int(level) + low): value
                                     for level, value in answer["probabilities"].items()}
                else:
                    probabilities = answer["probabilities"]
                answer = {
                    "probabilities": probabilities, "confidence": answer["confidence"],
                    "score": math.fsum(int(level) * value for level, value in probabilities.items()),
                }
            answers[key] = answer
        return {"answers": answers}


class SelfHosted:
    def __init__(self, runtime, model):
        self.runtime = runtime
        self.model = model

    async def classify(self, request):
        questions = request["questions"]
        prompts = [{
            "state": request["state"], "question_id": key, "question": question,
        } for key, question in questions.items()]
        completions = await self.runtime.complete_many(prompts)
        answers = {}
        for (key, question), raw in zip(questions.items(), completions, strict=True):
            answer = parse_json(raw)
            if question["type"] == "score":
                answer["score"] = math.fsum(
                    int(label) * value for label, value in answer["probabilities"].items()
                )
            answers[key] = answer
        return {"answers": answers}


class ClassificationService:
    def __init__(self, backend, timeout=10):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("classification timeout must be finite and positive")
        self.backend = backend
        self.timeout = timeout

    async def classify(self, request):
        questions = validate_questions(request)
        try:
            async with asyncio.timeout(self.timeout):
                payload = await self.backend.classify(request)
            return normalize(payload, questions, self.backend.model)
        except ClassificationError:
            raise
        except TimeoutError as error:
            raise ClassificationError(500, "timeout", "classification timed out") from error
        except (httpx.HTTPError, ValueError, TypeError, LookupError, AttributeError,
                ArithmeticError, RuntimeError, OSError, RecursionError) as error:
            raise ClassificationError(500, "inference_failed", "classification failed") from error
