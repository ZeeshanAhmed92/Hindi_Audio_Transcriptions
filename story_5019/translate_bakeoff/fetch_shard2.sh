#!/bin/bash
# Finish bodhan shard 2 with curl (huggingface_hub stalled twice): resume from the bytes on disk, give up a connection
# that drops under 100 KB/s for 30 s and retry, then check the SHA-256 Hugging Face lists for the file.
B=/home/mediaplanet/.cache/translate_bakeoff; F=$B/bodhan_hf/model-00002-of-00005.safetensors
SIZE=5637144712; SHA=d6f3d8817e38c47cafed04c87e5ab765f8a36391c07b029e8caee8a94fdadaa8
URL=https://huggingface.co/bodhan-ai/indic-translate/resolve/main/model-00002-of-00005.safetensors
H="Authorization: Bearer $(cat /home/mediaplanet/.cache/huggingface/token)"
log(){ echo "$(date '+%F %T') shard2: $*" >> $B/logs/download.log; }
log "curl resume from $(stat -c %s $F.part) bytes"
for i in $(seq 1 40); do
  [ "$(stat -c %s $F.part)" -ge $SIZE ] && break
  curl -s -L -C - -H "$H" --speed-limit 100000 --speed-time 30 -o $F.part "$URL"
  log "attempt $i: $(stat -c %s $F.part) of $SIZE bytes"
done
if [ "$(stat -c %s $F.part)" -eq $SIZE ] && [ "$(sha256sum $F.part | cut -d' ' -f1)" = "$SHA" ]; then
  mv $F.part $F; log "OK, sha256 matches"
else
  log "FAILED: size $(stat -c %s $F.part), sha256 check failed or incomplete"
fi
