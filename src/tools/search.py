import requests

from src.config import RAG_BASE_URL
from src.iam import get_access_token
from src.tools.crm import raise_http_error


def search_knowledge_base(query: str) -> str:
    try:
        response = requests.post(
            f"{RAG_BASE_URL}/api/v2/retrieve",
            headers={"Authorization": f"Bearer {get_access_token()}"},
            json={
                "knowledge_base_version": "latest",
                "query": query,
                "retrieval_configuration": {
                    "number_of_results": 3,
                    "retrieval_type": "SEMANTIC",
                },
            },
            timeout=30,
        )
        response.raise_for_status()
    except requests.HTTPError as error:
        if error.response is None:
            raise
        raise_http_error(error.response)

    results = response.json()["results"]

    if not results:
        return "Ответа в базе знаний не найдено"

    return "\n".join(result["content"] for result in results)
