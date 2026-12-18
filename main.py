from __future__ import annotations

from pathlib import Path
from src.processing import DataProcessor


DATA_PATH = "./data/purchases.csv"


def print_section(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def main():
    processor = DataProcessor(data_path=DATA_PATH)

    # Загрузка данных
    print_section("1. ЗАГРУЗКА ДАННЫХ")
    processor.load_data()
    processor.load_currency()
    print(f"Заказы: {processor.df.shape[0]} строк × {processor.df.shape[1]} колонок")
    print(f"Курсы валют: {processor.currency_df.shape[0]} строк")

    # Предобработка
    print_section("2. ПРЕДОБРАБОТКА")
    processor.preprocess()
    processor.filter_outliers(quantile=0.99)
    print(f"После очистки (дубликаты, типы, KZT в RUB): {len(processor.df_cleaned)}")
    print(f"После фильтрации revenue_rub по 99-му перцентилю: {len(processor.df_filtered)}")

    # Профили
    print_section("3. ПРОФИЛИ ПОЛЬЗОВАТЕЛЕЙ")
    processor.create_user_profiles(quantile=0.99)
    n_before = processor.df_profile.shape[0]
    n_after = processor.df_profile_filtered.shape[0]

    profile = processor.df_profile_filtered
    share_two = profile["is_two"].mean()
    mean_rev = profile["mean_revenue"].mean()
    median_orders = profile["events_visited"].median()

    print(f"Пользователей (до фильтрации events_visited): {n_before}")
    print(f"Пользователей (после фильтрации): {n_after}")
    print(f"Процент пользователей с 2 и более заказами: {(share_two * 100):.3f}%")
    print(f"Средняя выручка с заказа: {mean_rev:.3f} рублей")
    print(f"Медианное число заказов: {median_orders}")

    # Возврат по сегментам
    print_section("4. ВОЗВРАТ ПО СЕГМЕНТАМ ПЕРВОГО ЗАКАЗА")
    for seg in ("first_event_type", "first_order_device"):
        print(f"\nПо {seg}:")
        print(processor.retention_by_segment(seg).round(3).to_string())

    print("\n По дню недели первого заказа:")
    dow_stats = processor.retention_by_day_of_week().round(3)
    print(dow_stats.to_string())

    print("\nПо региону (топ-10):")
    print(processor.retention_by_segment("first_order_region", top_n=10).round(3).to_string())

    # Гипотезы
    print_section("5. ПРОВЕРКА ГИПОТЕЗ")
    h = processor.test_hypotheses()

    verdict1 = "ПОДТВЕРЖДЕНА" if h["h1_confirmed"] else "ОПРОВЕРГНУТА"
    print("\nГипотеза 1: спорт возвращает чаще, чем концерты")
    print(f"спорт: {h['h1_sport']}")
    print(f"концерты: {h['h1_concert']}")
    print(f"вывод: {verdict1}")

    verdict2 = "ПОДТВЕРЖДЕНА" if h["h2_confirmed"] else "ОПРОВЕРГНУТА"
    print("\nГипотеза 2: в популярных регионах выше возврат")
    print("Топ-10 регионов по числу пользователей (первый заказ):")
    print(h["h2_top10"].round(3).to_string())
    print(
        f"\nСредний возврат в топ-10 регионах : {h['h2_top10_mean']:.3f}\n"
        f"Средний возврат в остальных: {h['h2_others_mean']:.3f}"
    )
    print(f"Вывод: {verdict2}")

    # Корреляция через phi_k
    print_section("6. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ")
    corr = processor.correlation_analysis()
    corr_orders = (
        corr["events_visited"].drop("events_visited").sort_values(ascending=False).round(3)
    )
    print(corr_orders.to_string())

    print_section("7. ИТОГОВЫЙ ОТЧЁТ")
    print(
        f"""
            Данные
            -> Сырых заказов:  {processor.df.shape[0]}
            -> После очистки: {len(processor.df_cleaned)}
            -> Уникальных пользователей: {n_after}

            Подготовка данных
            -> Конвертация выручки KZT в RUB.
            -> Удалены полные дубликаты (без order_id).
            -> Нормализованы категориальные признаки (lower/strip).
            -> Отфильтрованы выбросы revenue_rub по 99-му перцентилю (~1% данных).
            -> Отфильтрованы аномалии events_visited по 99-му перцентилю.

            Ключевые показатели
            -> Доля повторных покупателей: {share_two:.3f}
            -> Средняя выручка с заказа: {mean_rev:.3f} рублей
            -> Медиана заказов на юзера: {median_orders:.3f}

            Возвраты по дням недели
            -> Retention по дням недели:
                от {dow_stats['retention'].min():.2f} до {dow_stats['retention'].max():.2f}
                День недели первого заказа не оказывает заметного влияния на удержание.

            Выводы по гипотезам
            -> Гипотеза №1 (спорт > концерты по возврат): {verdict1}
            -> Гипотеза №2 (топ-регионы > менее активных по возврат): {verdict2}
            -> Популярность региона не гарантирует высокий возврат

            Наиболее связанные с числом заказов признаки (phi_k):
            -> days_since_prev_mean - {corr_orders.get('days_since_prev_mean', 0):.3f}
            -> mean_revenue - {corr_orders.get('mean_revenue', 0):.3f}
            -> first_order_date - {corr_orders.get('first_order_date', 0):.3f}

            Слабосвязанные признаки:
            -> first_order_device, first_order_region, first_event_type (< 0.1).

            Рекомендации заказчику
            1. Разобрать причины пониженного возврат на спортивных событиях:
                категория популярна, но удерживает хуже среднего.
            2. Стимулировать первую покупку скидкой, так как новички берут дешёвые
                билеты «на пробу», после чего возвращаются с более дорогими заказами.
            3. Проверить интерфейс десктопной версии: доля возвратов с десктопа выше,
                чем с мобильных, при этом мобильный трафик является основным.
            """
    )


if __name__ == "__main__":
    main()