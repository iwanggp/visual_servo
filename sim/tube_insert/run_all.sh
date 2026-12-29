#!/bin/bash
# 依次跑闭环的各个批次：一批一个进程（一次只有一个 Isaac），跑完一批存一批。
# 已经有结果文件（output/tube_insert/closed_loop/<批次>.json）的批次跳过，所以中断后原样再运行一遍就能接着跑。
# 滞后抽查不合格的批次，结果会存成 <批次>.滞后不合格.json，这里自动重跑，最多 3 遍；每一遍都记在 run_all.status 里。
# 用法：bash sim/tube_insert/run_all.sh            # 跑全部
#       bash sim/tube_insert/run_all.sh 批次名...   # 只跑指定的
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
PY=/home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python
OUT=output/tube_insert/closed_loop
ALL="pairing main main_oldseed wrong_hole review_block jam_real
handeye_rot handeye_rot_fine handeye_rot_direct handeye_trans handeye_trans_fine handeye_trans_direct
rack_tilt rack_tilt_more combined delay delay_more delay_noise noise occlusion
handeye_rot_old4243 handeye_rot_fine_old4243 handeye_rot_direct_old4243 handeye_trans_old4243 handeye_trans_fine_old4243 handeye_trans_direct_old4243
rack_tilt_old4243 rack_tilt_more_old4243 delay_old4243 demo"
mkdir -p $OUT
for b in ${@:-$ALL}; do
  if [ -f $OUT/$b.json ]; then echo "$(date +%T) $b 已有结果，跳过" >> $OUT/run_all.status; continue; fi
  for try in 1 2 3; do
    timeout 7200 $PY sim/tube_insert/closed_loop.py --batch $b > $OUT/$b.log 2>&1
    code=$?
    if [ -f $OUT/$b.json ]; then echo "$(date +%T) $b 第 $try 遍 exit $code 完成" >> $OUT/run_all.status; break; fi
    if [ -f $OUT/$b.滞后不合格.json ]; then mv $OUT/$b.滞后不合格.json $OUT/$b.滞后不合格.第${try}遍.json; fi
    cp $OUT/$b.log $OUT/$b.第${try}遍失败.log
    echo "$(date +%T) $b 第 $try 遍 exit $code 没有得到合格的结果（滞后抽查不合格或中途退出）" >> $OUT/run_all.status
  done
done
echo "$(date +%T) 全部跑完" >> $OUT/run_all.status
