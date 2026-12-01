from __future__ import annotations

import json
from types import SimpleNamespace

import main
from scout import storage
from scout.chat import ChatResponseError, ask_follow_up_questions, build_plan
from scout.i18n import TAMIL_REVIEW_NOTICE


class FakeMessages:
    def __init__(self, value):
        self.value = value
        self.call = None

    def create(self, **kwargs):
        self.call = kwargs
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(self.value, ensure_ascii=False))]
        )


class FakeClient:
    def __init__(self, value):
        self.messages = FakeMessages(value)


def reviewed_guide():
    return {
        "disease": "Tomato_Early_blight",
        "symptoms": ["Guide-verified symptom detail."],
        "organic_options": ["Exact reviewed guide option."],
        "chemical_options": [],
        "prevention": [],
        "when_to_call_expert": "",
        "reviewed_by": "Agronomist",
        "reviewed_on": "2026-12-01",
    }


def test_follow_up_questions_use_configured_anthropic_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    client = FakeClient({"questions": ["Question from the guide?"], "needs_expert": False})

    result = ask_follow_up_questions(reviewed_guide(), "en", client)

    assert result["questions"] == ["Question from the guide?"]
    assert client.messages.call["model"] == "test-model"
    assert client.messages.call["max_tokens"] == 700


def test_plan_rejects_text_not_from_reviewed_guide(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    client = FakeClient(
        {
            "plan": [{"source": "Invented treatment.", "text": "Invented treatment."}],
            "needs_expert": False,
        }
    )

    try:
        build_plan(reviewed_guide(), ["yes"], "en", client)
    except ChatResponseError as error:
        assert "not grounded" in str(error)
    else:
        raise AssertionError("Ungrounded plan text should be rejected")


def test_tamil_plan_keeps_exact_source_and_translation_notice(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    client = FakeClient(
        {
            "plan": [
                {
                    "source": "Exact reviewed guide option.",
                    "text": "வழிகாட்டியில் உள்ள உரை.",
                }
            ],
            "needs_expert": False,
        }
    )

    result = build_plan(reviewed_guide(), ["yes"], "ta", client)

    assert result["plan"][0]["source"] == "Exact reviewed guide option."
    assert result["plan"][0]["text"]
    assert TAMIL_REVIEW_NOTICE == "Tamil text needs native-speaker review."


def test_chat_api_requires_reviewed_guide(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "scans.sqlite3")
    scan_id = storage.record_scan(
        predicted_class="Tomato_Septoria_leaf_spot",
        confidence=90,
        model_version="tomato-cnn-v1",
        image_filename="uuid.png",
    )

    response = main.app.test_client().post(
        "/api/chat",
        json={"scan_id": scan_id, "language": "ta"},
    )

    assert response.status_code == 409
    assert response.get_json()["code"] == "guide_not_reviewed"
    assert response.get_json()["translation_review"] == TAMIL_REVIEW_NOTICE


def test_chat_api_runs_two_step_flow_for_reviewed_guide(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_PATH", tmp_path / "scans.sqlite3")
    scan_id = storage.record_scan(
        predicted_class="Tomato_Early_blight",
        confidence=90,
        model_version="tomato-cnn-v1",
        image_filename="uuid.png",
    )
    monkeypatch.setattr(main, "get_reviewed_guide", lambda *_args: reviewed_guide())
    monkeypatch.setattr(
        main,
        "ask_follow_up_questions",
        lambda *_args: {"questions": ["இந்த அறிகுறி உள்ளதா?"], "needs_expert": False},
    )
    monkeypatch.setattr(
        main,
        "build_plan",
        lambda *_args: {
            "plan": [
                {
                    "source": "Exact reviewed guide option.",
                    "text": "வழிகாட்டியில் உள்ள உரை.",
                }
            ],
            "needs_expert": False,
        },
    )
    client = main.app.test_client()

    question_response = client.post(
        "/api/chat",
        json={"scan_id": scan_id, "language": "ta"},
    )
    plan_response = client.post(
        "/api/chat",
        json={"scan_id": scan_id, "language": "ta", "answers": ["ஆம்"]},
    )

    assert question_response.status_code == 200
    assert question_response.get_json()["phase"] == "follow_up"
    assert question_response.get_json()["translation_review"] == TAMIL_REVIEW_NOTICE
    assert plan_response.status_code == 200
    assert plan_response.get_json()["phase"] == "plan"
    assert plan_response.get_json()["plan"][0]["source"] == "Exact reviewed guide option."


def test_chat_page_is_separate_from_existing_index():
    response = main.app.test_client().get("/chat")

    assert response.status_code == 200
    assert b"/api/chat" in response.data
    assert b"native-speaker review" in response.data
