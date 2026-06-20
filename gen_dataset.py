import os
from time import sleep
import warnings
from dotenv import load_dotenv
from tqdm import tqdm

from learn.database.models import VacancyView
from learn.gamma import Personal_info_deletedChatClient
from learn.prompt import system_prompt
from learn.database import Database

warnings.filterwarnings("ignore")

load_dotenv("./.env")
api_key: str | None = os.getenv("Personal_info_deleteds_api_key")
db_connect_string: str | None = os.getenv("db_connect_string")

client = Personal_info_deletedChatClient(api_key=api_key, system_prompt=system_prompt)
database = Database(connect_string=db_connect_string)

vacs: list[VacancyView] = database.get_vacancies(
    per_page=1000, page=2, only_flyin=True, verbose=True
)

# c = 1
with open("dataset3.csv", mode="a", encoding="utf-8") as f:
    for vac in tqdm(vacs):
        try:
            generated: str = client.generate(
                user_prompt=vac.description, clear_history=True
            )
            f.write(f"{vac.description}|||sep|||{generated}|||end|||")
            sleep(60)
            # c = 1
        except Exception as e:
            print(e)
            continue
            # print(f"Задержка {c * 60} секунд...")
            # sleep(c * 60)
            # c += 1
