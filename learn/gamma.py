import requests
from typing import Optional, List, Dict, Any
import logging
import urllib3
import ssl

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomHttpAdapter(requests.adapters.HTTPAdapter):
    # "Transport adapter" that allows us to use custom ssl_context.

    def __init__(self, ssl_context=None, **kwargs):
        self.ssl_context = ssl_context
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False):
        self.poolmanager = urllib3.poolmanager.PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            ssl_context=self.ssl_context,
        )


def get_legacy_session():
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx.options |= 0x4  # OP_LEGACY_SERVER_CONNECT
    session = requests.session()
    session.mount("https://", CustomHttpAdapter(ctx))
    return session


class Personal_info_deletedChatClient:
    """
    Клиент для работы с API LLM (на примере модели Personal_info_deleted).
    Обеспечивает безопасность, обработку ошибок и ведение истории диалога.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "Personal_info_deleted",
        base_url: str = "Personal_info_deleted",
        timeout: int = 30,
        system_prompt: Optional[str] = None,
    ) -> None:
        """
        Инициализация клиента.

        :param api_key: Bearer токен авторизации.
        :param model: Имя модели для генерации.
        :param base_url: URL endpoint API.
        :param timeout: Таймаут запроса в секундах.
        :param system_prompt: Системная инструкция (опционально).
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.system_prompt = system_prompt

        # История сообщений для поддержки контекста диалога
        self.messages: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        """Добавляет сообщение в историю диалога."""
        if role not in ["user", "assistant", "system"]:
            raise ValueError(
                f"Недопустимая роль: {role}. Возможны: user, assistant, system."
            )

        self.messages.append({"role": role, "content": content})

    def _build_payload(self) -> Dict[str, Any]:
        """Формирует тело запроса с учетом системного промпта."""
        payload = {"model": self.model, "messages": []}

        # Если есть системный промпт, добавляем его первым
        if self.system_prompt:
            payload["messages"].append(
                {"role": "system", "content": self.system_prompt}
            )

        # Добавляем историю сообщений
        payload["messages"].extend(self.messages)

        return payload

    def generate(self, user_prompt: str, clear_history: bool = False) -> str:
        """
        Генерирует ответ от модели на основе промпта пользователя.

        :param user_prompt: Текст вопроса.
        :param clear_history: Если True, очищает историю перед запросом (сброс контекста).
        :return: Сгенерированный текст ответа.
        """
        # Очистка истории по необходимости
        if clear_history:
            self.messages = []

        # Добавляем сообщение пользователя
        self.add_message("user", user_prompt)

        payload = self._build_payload()

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        try:
            logger.info(f"Отправка запроса к модели {self.model}...")

            response = get_legacy_session().post(
                url=self.base_url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
                # verify=False,
            )

            # Проверка статус-кода
            if not response.ok:
                # Пытаемся получить текст ошибки для отладки
                error_detail = response.text[:500]  # Обрезаем длинный ответ
                raise requests.HTTPError(
                    f"Ошибка HTTP {response.status_code}: {error_detail}"
                )

            # Парсинг JSON ответа
            data = response.json()

            # Валидация структуры ответа
            if "choices" not in data or not data["choices"]:
                raise ValueError("Ответ API не содержит ожидаемой структуры 'choices'.")

            content = data["choices"][0]["message"]["content"]

            # Добавляем ответ ассистента в историю
            self.add_message("assistant", content)

            logger.info("Запрос успешно выполнен.")
            return content

        except requests.exceptions.Timeout:
            logger.error("Превышен таймаут запроса.")
            raise ConnectionError("Время ожидания ответа истекло.")
        except requests.exceptions.RequestException as e:
            logger.error(f"Ошибка сети: {e}")
            raise ConnectionError(f"Не удалось установить соединение: {e}")
        except ValueError as e:
            logger.error(f"Ошибка валидации ответа: {e}")
            raise e

    def get_history(self) -> List[Dict[str, str]]:
        """Возвращает текущую историю диалога."""
        return self.messages.copy()

    def clear_history(self) -> None:
        """Очищает историю диалога."""
        self.messages = []
