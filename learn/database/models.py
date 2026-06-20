from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Integer,
    String,
    DateTime,
    Float,
    ForeignKey,
)
from sqlalchemy.orm import relationship, declarative_base

Base = declarative_base()


class VacancyTable(Base):
    __tablename__ = "vacancy"
    id = Column(Integer, primary_key=True)
    data = Column(JSON)

    vacancy_data = relationship(
        "VacancyDataTable", back_populates="vacancy", uselist=False
    )
    vacancy_view = relationship("VacancyView", back_populates="vacancy", uselist=False)


class VacancyDataTable(Base):
    __tablename__ = "vacancydata"
    vacancy_id = Column(Integer, ForeignKey("vacancy.id"), primary_key=True)
    extracted_work_format = Column(String)
    extracted_transport = Column(String)
    flyout_days_work = Column(String)
    transport_model = Column(String)
    transport_mark = Column(String)
    transport_name = Column(String)
    salary_coef = Column(Float)
    coords = Column(String)

    vacancy = relationship("VacancyTable", back_populates="vacancy_data")


class VacancyView(Base):
    __tablename__ = "vacancyview"
    vacancy_id = Column(Integer, ForeignKey("vacancy.id"), primary_key=True)

    name = Column(String)
    area_id = Column(Integer)
    area_name = Column(String)
    salary_from = Column(Integer)
    salary_to = Column(Integer)
    salary_currency = Column(String)
    salary_gross = Column(Boolean)
    type_name = Column(String)
    address_city = Column(String)
    address_raw = Column(String)
    experience_name = Column(String)
    schedule_name = Column(String)
    employment_name = Column(String)
    employer_id = Column(Integer)
    employer_name = Column(String)
    description = Column(String)

    published_at = Column(DateTime)
    created_at = Column(DateTime)
    archived = Column(Boolean)

    coords = Column(String)

    vacancy = relationship("VacancyTable", back_populates="vacancy_view", uselist=False)


class ScanInfoTable(Base):
    """Таблица информации о дате начала сканирования

    Args:
        Base (_type_): Base
    """

    __tablename__ = "scaninfo"

    id = Column(Integer, primary_key=True, autoincrement=True)
    scan_time_start = Column(DateTime, nullable=False)
    scan_time_end = Column(DateTime, nullable=False)
