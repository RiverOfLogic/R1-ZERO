#!/bin/bash
set -x

# 无论从哪个目录调用，都切到仓库根目录，保证下面的相对路径一致
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN   # 单卡用 flash-attn 后端
export TOKENIZERS_PARALLELISM=false

# 开训前先清理上一次残留的进程和显存（崩溃/中断后常有僵尸进程占着 GPU）。
# 只杀 ray / verl / vllm 相关进程，不会误杀当前脚本或其它无关程序；命令不存在也不报错。
echo "[cleanup] stopping leftover ray / verl / vllm processes ..."
ray stop --force 2>/dev/null || true
pkill -9 -f "verl.trainer.main_ppo" 2>/dev/null || true
pkill -9 -f "ray::"                 2>/dev/null || true
pkill -9 -f "vllm"                  2>/dev/null || true
sleep 3
echo "[cleanup] GPU state after cleanup:"
nvidia-smi 2>/dev/null || true

# 路径来自唯一配置 src/paths.py（Python 和这里读同一份），改路径只改那一个文件。
# 这行把 BASE_MODEL / DATA_DIR / CHECKPOINTS_DIR / REWARD_FN 等作为环境变量导入。
eval "$(python3 "$REPO_ROOT/src/paths.py" --export)"

MODEL_PATH="$BASE_MODEL"                       # 训练用的基座模型目录（见 src/paths.py）
# DATA_DIR / REWARD_FN / CHECKPOINTS_DIR 已由上面的 paths.py 导出，直接用。

# 实验名（这是训练开关，不是路径）：想开一个「全新、不续训」的实验就改 EXP_NAME。
# checkpoint 目录 / wandb run 名 / tensorboard 目录都会跟着换新，互不覆盖。
# EXP_NAME 不变时重跑 = 默认 resume_mode=auto 会从最新 checkpoint 自动续训。
PROJECT_NAME="r1zero-gsm8k"
EXP_NAME="qwen1.5b-grpo"
CKPT_DIR="$CHECKPOINTS_DIR/$PROJECT_NAME/$EXP_NAME"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/test.parquet \
    data.train_batch_size=32 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.dataloader_num_workers=2 \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.lora.merge=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.max_model_len=1600 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=0.8 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    reward.custom_reward_function.path=$REWARD_FN \
    reward.custom_reward_function.name=compute_score \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    "trainer.logger=[console,wandb]" \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXP_NAME \
    trainer.total_epochs=3 \
    trainer.save_freq=50 \
    trainer.test_freq=10 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.max_critic_ckpt_to_keep=2 \
    trainer.default_local_dir=$CKPT_DIR

/usr/bin/shutdown