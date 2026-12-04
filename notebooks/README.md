# Учебные практики 14–15: запуск через DataSphere Jobs CLI

Это реальные облачные вычисления на **одной CPU c1.4**, без управления браузером. Стандартный `nbclient` последовательно выполняет два ноутбука внутри задания DataSphere и сохраняет настоящие `execution_count` и `outputs`. Выводы не восстанавливаются из JSON. В выполненном ноутбуке 15 есть таблица, два изображения и Markdown-вывод о выборе модели и ничьей.

## Подготовка

Нужны авторизованный `yc` и отдельный официальный DataSphere CLI (`datasphere==0.10.0`, рекомендуется отдельное Python-окружение). `datasphere` использует профиль `yc`; токены в код вставлять не нужно.

Данные — реальные UCI Wine из официальной поставки scikit-learn:

```bash
python -c "from sklearn.datasets import load_wine; load_wine(as_frame=True).frame.to_csv('wine.csv', index=False)"
yc storage s3api put-object --bucket YOUR_BUCKET --key educational-model-deployment/course/data/wine.csv --body wine.csv --content-type text/csv
```

В исходных ноутбуках `educational_pr14_datasphere.ipynb` и `educational_pr15_datasphere.ipynb` изменить `DATA_URL`, если бакет/префикс отличаются. Для другого проекта обновить его имя в метаданных. Не делайте личные данные публичными: здесь публичны только учебные UCI Wine и обезличенные результаты.

Загрузить исходники и создать приватные одночасовые разрешения на запись ровно девяти результатов:

```bash
# Из корня репозитория:
yc storage s3api put-object --bucket YOUR_BUCKET --key educational-model-deployment/course/pr14/source.ipynb --body notebooks/educational_pr14_datasphere.ipynb
yc storage s3api put-object --bucket YOUR_BUCKET --key educational-model-deployment/course/pr15/source.ipynb --body notebooks/educational_pr15_datasphere.ipynb
cd notebooks
python generate_upload_config.py --bucket YOUR_BUCKET --prefix educational-model-deployment/course
```

`educational_model_deployment_runtime.json` — **временные разрешения на запись**, не результат работы. Файл игнорируется Git. Не публиковать и не включать в ZIP. Команды генерации не печатают подписанные URL.

## Запуск и получение результатов

Из каталога `notebooks`, где находятся `job.yaml`, исходники runner и приватный runtime:

```bash
datasphere --profile default project job execute -p YOUR_PROJECT_ID -c job.yaml --async -o launch.json
# Взять job_id из launch.json:
datasphere --profile default project job get --id JOB_ID --format json
datasphere --profile default project job set-data-ttl --id JOB_ID --days 1
# Только после SUCCESS:
datasphere --profile default project job download-files --id JOB_ID --with-logs --output-dir downloaded
```

Если команда `datasphere` не в PATH, указать полный путь к executable своего окружения. Перед новым запуском изменить name в job.yaml на уникальное имя.

В конфигурации разрешена **только c1.4**, без GPU, расширенных дисков и подключения чужого хранилища проекта. Python 3.11 и зависимости заданы явно в `job_requirements.txt`. IPython 8.30.0 закреплён для совместимости с Matplotlib 3.8.4. У процесса предел 540 секунд; при завершении задания вычислительные ресурсы Jobs освобождаются автоматически. Время подготовки окружения контролируется отдельно статусом задания; зависшее задание можно отменить `datasphere project job cancel --id JOB_ID`.

`job_entrypoint.py` создаёт приватную рабочую копию runtime и запускает `cloud_runner.py`. Runner читает исходники из Object Storage, исполняет их живыми ядрами, проверяет единый execution_id и отсутствие ошибок/секретов, добавляет вывод к практике 15 и выгружает выполненные ноутбуки обратно в S3. В `outputs` задания перечислены два `.ipynb`, квитанция выполнения и семь ML-артефактов; CLI скачивает эти файлы штатным способом.

## Безопасность и хранение

Рабочая копия runtime удаляется после выполнения; локальный исходный runtime удалить вручную после получения результатов. Сервис Jobs может сохранять входной файл в своём кэше до срока TTL, поэтому установлен 1 день, а сами URL истекают через 1 час. Кэш/логи/входные данные не являются публичными материалами сдачи. В репозиторий попадают только проверенные выполненные ноутбуки без секретов.

Joblib использует pickle: не загружать модели из недоверенных источников, учитывать версии sklearn. Чтобы просто просмотреть выполненные ноутбуки, повторно запускать вычисления не требуется.

## Методика и ограничения

178 наблюдений, 13 признаков, три сорта; train/test 133/45, stratify, seed=42. Практика 14 — LogisticRegression со StandardScaler. Практика 15 — LogisticRegression, SVC, RandomForestClassifier; одинаковая выборка для сравнения, основная метрика macro-F1, дополнительные accuracy и balanced accuracy. Графики показывают качество и время fit.

Holdout, по которому выбирается победитель, не является независимой финальной оценкой после выбора. При равной macro-F1 применяется алфавитное имя, а не заявление о превосходстве. Малый набор и одно разбиение ограничивают надёжность.

Источник: UCI Wine, https://doi.org/10.24432/C5PC7J , CC BY 4.0. Только учебный проект, не для production.
