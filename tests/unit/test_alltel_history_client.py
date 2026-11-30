import httpx
import pytest

from assistant.services.alltel24.history import list_calls, valid_api_base


def test_alltel_history_base_validation():
    assert valid_api_base('https://lk.alltel24.ru')
    assert not valid_api_base('https://lk.alltel24.ru.example.invalid')
    assert not valid_api_base('http://lk.alltel24.ru')


@pytest.mark.asyncio
async def test_alltel_history_read_only_mock(monkeypatch):
    from assistant.services.alltel24 import history

    def handler(request):
        assert request.method == 'GET'
        assert request.url.path == '/api/company/v1/statistics/list'
        assert request.url.params['filters[client_number]'] == '+70000000002'
        assert request.headers['Authorization'] == 'Bearer test-secret'
        return httpx.Response(200, json={'data': {'calls': []}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(history.httpx, 'AsyncClient', lambda **kwargs: client)
    status, body = await list_calls('https://lk.alltel24.ru', 'test-secret', '+70000000002', 1)
    assert status == 200
    assert body == {'data': {'calls': []}}
    assert 'test-secret' not in str(body)
