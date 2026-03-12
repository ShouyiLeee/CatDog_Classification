FROM pytorch/torchserve:0.9.0-cpu

USER root
RUN pip install --no-cache-dir "Pillow>=10.0.0" "torchvision>=0.16.0"

# Copy model store and config
COPY serving/torchserve/model_store/ /home/model-server/model-store/
COPY serving/torchserve/config.properties /home/model-server/config.properties

USER model-server

EXPOSE 8080 8081 8082

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8081/models || exit 1

CMD ["torchserve", \
     "--start", \
     "--ncs", \
     "--model-store", "/home/model-server/model-store", \
     "--ts-config", "/home/model-server/config.properties"]
