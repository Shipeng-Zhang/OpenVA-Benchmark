"""Optional device-memory sampling around the entire OpenVA replay workload."""
import asyncio
import csv
import json
import subprocess
from datetime import datetime


async def run_with_memory(args, replay):
    if args.memory_gpu is None or args.validate_only:
        return await replay(args)
    if args.resume or args.latency_only:
        raise ValueError('Memory sampling requires a new full-response run, without --resume or --latency-only')
    if args.output.exists():
        raise ValueError('Memory sampling requires a new output directory')
    fields = subprocess.check_output([
        'nvidia-smi', '-i', str(args.memory_gpu), '--query-gpu=index,name,memory.total',
        '--format=csv,noheader,nounits'], text=True).strip()
    gpu, name, total = next(csv.reader([fields]))
    args.output.mkdir(parents=True)
    (args.output/'hardware.json').write_text(json.dumps({
        'physical_gpu_index': int(gpu), 'gpu_name': name.strip(), 'total_memory_mib': int(total),
        'scope': 'whole-device memory.used; includes other processes on the device',
        'sampling_interval_s': 1, 'baseline_samples': 3,
    }, indent=2)+'\n')
    stop = asyncio.Event()
    async def collect():
        with (args.output/'gpu_memory.csv').open('a', newline='') as f:
            w = csv.writer(f)
            async def sample():
                used = await asyncio.to_thread(subprocess.check_output, [
                    'nvidia-smi', '-i', str(args.memory_gpu), '--query-gpu=memory.used',
                    '--format=csv,noheader,nounits'], text=True)
                w.writerow([int(gpu), datetime.now().strftime('%Y/%m/%d %H:%M:%S.%f'), int(used.strip())])
                f.flush()
            for _ in range(3):
                await sample()
                await asyncio.sleep(1)
            ready.set()
            while not stop.is_set():
                await sample()
                try:
                    await asyncio.wait_for(stop.wait(), 1)
                except asyncio.TimeoutError:
                    pass
    ready = asyncio.Event()
    task = asyncio.create_task(collect())
    readiness = asyncio.create_task(ready.wait())
    try:
        await asyncio.wait([task, readiness], return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            await task  # Fail before replay if the sampler cannot start.
        replay_task = asyncio.create_task(replay(args))
        done, _ = await asyncio.wait([task, replay_task], return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            replay_task.cancel()
            await asyncio.gather(replay_task, return_exceptions=True)
            await task
        await replay_task
    finally:
        readiness.cancel()
        stop.set()
        await task
