#!/usr/bin/env bash
# All LoRA runs: 3 initialisations x 3 ranks on the full darkening range, then 2 and 4 adapters by tone interval.
set -e
python -m src.lora.split
python -m src.lora.eval base
for init in random pissa soma; do
  for rank in 4 8 16; do
    python -m src.lora.train ${init}_r${rank} $rank $init 0 36
    python -m src.lora.eval ${init}_r${rank}
  done
done
# intervals in L* darkening units: 8 ~ ITA 10°, 26 ~ ITA -30°
python -m src.lora.train int2_a 16 random 8 26;  python -m src.lora.eval int2_a
python -m src.lora.train int2_b 16 random 26 36; python -m src.lora.eval int2_b
python -m src.lora.train int4_a 16 random 5 13;  python -m src.lora.eval int4_a
python -m src.lora.train int4_b 16 random 13 21; python -m src.lora.eval int4_b
python -m src.lora.train int4_c 16 random 21 29; python -m src.lora.eval int4_c
python -m src.lora.train int4_d 16 random 29 37; python -m src.lora.eval int4_d
# convergence: 10 epochs with a measurement after each
python -m src.lora.train ep10 8 random 0 36 10; python -m src.lora.eval ep10
# PASSION as negative examples, two penalty weights
python -m src.lora.train neg_w1 8 random 0 36 4 1;     python -m src.lora.eval neg_w1
python -m src.lora.train neg_w03 8 random 0 36 4 0.3;  python -m src.lora.eval neg_w03
# augmentation control: the same adapter trained without darkening
python -m src.lora.train noaug 8 random 0 0; python -m src.lora.eval noaug
# full fine-tuning of all weights for comparison with LoRA
python -m src.lora.train full 0 full 0 36; python -m src.lora.eval full
# training time and memory, brightening of dark photos without training
python -m src.lora.cost
python -m src.lora.brighten_baseline
