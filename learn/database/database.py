from tqdm import tqdm
from typing import Optional
from sqlalchemy import create_engine, func
from sqlalchemy.orm import Session, selectinload, Query

from learn.database.models import (
    Base,
    VacancyTable,
    VacancyDataTable,
    VacancyView,
)


class Database:
    def __init__(self, connect_string: str) -> None:
        """Объявление класса Database

        Args:
            connect_string (str): Соединение с бд
        """

        self.engine = create_engine(connect_string)
        Base.metadata.create_all(self.engine)

    # TODO: TEST
    def get_vacancies(
        self,
        per_page: Optional[int] = None,
        page: Optional[int] = None,
        only_flyin: bool = False,
        crosstables: bool = True,
        verbose: bool = False,
    ) -> list[VacancyView]:
        """Общий метод для получения вакансий
        Args:
            per_page (Optional[int], optional): Пагинация, количество на странице. Defaults to None.
            page (Optional[int], optional): Пагинация, номер страницы. Defaults to None.
            only_flyin (bool, optional): Только вахтовые вакансии. Defaults to False.
            crosstables (bool, optional): Подключать кросс-таблицы. Defaults to True.
            verbose (bool, optional): Вывод прогресс бара. Defaults to False.
        Returns:
            list[VacancyView]: Вакансии
        """
        session = Session(self.engine)
        query: Query = session.query(VacancyView).yield_per(2048)
        pbar: tqdm = tqdm(
            total=per_page or self.get_vacancies_count(flyin=only_flyin),
            desc="Загрузка вакансий",
            unit="вак.",
            disable=not verbose,
        )
        if only_flyin:
            query = query.filter(VacancyView.schedule_name == "Вахтовый метод")
        if per_page and page:
            query = query.offset((page - 1) * per_page).limit(per_page)
        if crosstables:
            query = query.options(
                selectinload(VacancyView.vacancy).selectinload(
                    VacancyTable.vacancy_data
                )
            )
        vacancies: list[VacancyView] = []
        try:
            for vacancy in query:
                if len(vacancies) > per_page:
                    break

                vacancies.append(vacancy)
                pbar.update(1)

        finally:
            pbar.close()
            session.close()
        return vacancies

    def get_all_vacancies(self) -> list[VacancyTable]:
        """Возвращает все вакансии

        Returns:
            list[VacancyTable]: Вакансии
        """

        return self.get_vacancies()

    def get_flyin_vacancies(self) -> list[VacancyTable]:
        """Получение вакансий с schedule_name == "Вахтовый метод"

        Returns:
            list[VacancyTable]: Список вакансий
        """

        return self.get_vacancies(only_flyin=True)

    def get_vacancies_paginated(
        self, per_page: int, page: int, flyin: bool = False
    ) -> list[VacancyView]:
        """Получение вакансий по страницам

        Args:
            per_page (int): За страницу
            page (int): Страница
            flyin (bool, optional): Флаг Вахтового метода. Defaults to False

        Raises:
            ValueError: Неверно задан параметр per_page или page

        Returns:
            list[VacancyTable]: Список вакансий страницы
        """

        return self.get_vacancies(per_page=per_page, page=page, only_flyin=flyin)

    def get_vacancies_count(self, flyin: bool = False) -> int:
        """Получение количества вакансий

        Args:
            flyin (bool, optional): Флаг Вахтового метода. Defaults to False

        Returns:
            int: Количество вакансий
        """

        with Session(self.engine) as session:
            if flyin:
                count: int = (
                    session.query(func.count(VacancyView.vacancy_id))
                    .filter(VacancyView.schedule_name == "Вахтовый метод")  # TODO: TEST
                    .scalar()
                )
            else:
                count: int = session.query(func.count(VacancyView.vacancy_id)).scalar()

        return count

    # TODO
    def process_vacancy(self, attrs: dict) -> None:
        """Сохранение вакансии

        Args:
            attrs (dict): Список атрибутов
        """

        with Session(self.engine) as session:
            vacancy_data = VacancyDataTable(
                vacancy_id=attrs["id"],
                extracted_work_format=attrs["work_format"],
                flyout_days_work=attrs["flyout_days_work"],
                extracted_transport=attrs["extracted_transport"],
                transport_mark=attrs["transport_mark"],
                transport_model=attrs["transport_model"],
                transport_name=attrs["transport_name"],
            )
            session.merge(vacancy_data)
            session.commit()
