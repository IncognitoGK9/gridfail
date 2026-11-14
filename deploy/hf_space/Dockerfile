FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user src ./src
COPY --chown=user models ./models
RUN chown -R user:user /home/user/app
USER user
ENV PYTHONPATH=/home/user/app/src GRIDFAIL_MODEL=/home/user/app/models/gridfail-survival-v0.pt
EXPOSE 7860
CMD ["uvicorn", "gridfail.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
