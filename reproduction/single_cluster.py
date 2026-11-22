"""Finish exactly one selected evolution job, then stop without downstream jobs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import signal
import time
import traceback

from reproduction import pipeline


def export_agents(run, job):
    output = Path(job['output_dir'])
    progress = pipeline.read_json(output / 'training_progress.json', {})
    results = pipeline.read_json(output / 'Unimal-v0_results.json', {})
    pool = Path(progress['pool_root'])
    iteration = str(progress['iteration'])
    agents = []
    for name, values in results.items():
        if not name.isdigit():
            continue
        rewards = values.get('reward', {}).get('reward', [])[-100:]
        if rewards:
            agents.append({'walker': name, 'training_reward_last100_mean': sum(rewards) / len(rewards)})
    agents.sort(key=lambda row: (-row['training_reward_last100_mean'], int(row['walker'])))
    destination = run / 'single_cluster_00'
    for rank, agent in enumerate(agents[:3], 1):
        for source_dir, target_dir, extension in [('xml_step', 'xml', '.xml'),
                                                ('unimal_pkl_recons_sample', 'pkl', '.pkl')]:
            source = pool / source_dir / iteration / (agent['walker'] + extension)
            target = destination / 'top_agents' / target_dir / ('rank{}_agent{}{}'.format(rank, agent['walker'], extension))
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
                    raise ValueError('Existing single-cluster export differs: ' + str(target))
            else:
                shutil.copy2(str(source), str(target))
            agent[target_dir] = str(target)
    rewards = results.get('__env__', {}).get('reward', {}).get('reward', [])[-100:]
    summary = {'scope': 'single_cluster', 'job_id': job['id'], 'cluster': job.get('cluster', 0),
               'completed_unix': time.time(), 'completed_training_steps': progress['completed_training_steps'],
               'completed_updates': progress['iteration'] + 1,
               'training_reward_last100_mean': sum(rewards) / len(rewards) if rewards else None,
               'agents_ranked_by_training_reward': agents, 'independent_unseen_task_evaluation': False,
               'policy': str(output / 'Unimal-v0.pt'), 'results': str(output / 'Unimal-v0_results.json'),
               'downstream_jobs_cancelled_by_user': True}
    pipeline.write_json(destination / 'summary.json', summary)
    return summary


class SingleClusterPipeline(pipeline.Pipeline):
    def run_pipeline(self):
        scope = pipeline.read_json(self.run / 'execution_scope.json', {})
        if scope.get('mode') != 'single_cluster' or not scope.get('stop_after_selected_job'):
            raise ValueError('Explicit single-cluster execution scope is required')
        identifier = scope['selected_job']
        plan = pipeline.read_json(self.run / 'plans/evolution_jobs.json', {})
        matches = [job for job in plan.get('jobs', []) if job['id'] == identifier]
        if len(matches) != 1:
            raise ValueError('Selected job is missing or duplicated in the frozen plan')
        job = matches[0]
        self.state.update(scope='single_cluster', selected_job=identifier, stop_after_selected_job=True)
        self.state['stages']['evolution'].update(total=1, original_total=40, selected_clusters=[job['cluster']])
        for name, original in [('evaluation', 4000), ('finetune', 40)]:
            self.state['stages'][name].update(status='cancelled_by_user', total=0,
                                              original_total=original, completed=0, running=0, failed=0)
        self.verify_inputs()
        self.save()
        self.stage('evolution', [job], concurrency=1)
        summary = export_agents(self.run, job)
        self.state.update(status='completed_single_cluster', stage='completed_single_cluster',
                          finished_unix=time.time(), single_cluster_summary=summary,
                          active_jobs=[], needs_attention=False, blocked_jobs=[])
        self.save()
        self.report(force=True)
        pipeline.log('Selected cluster completed; all other clusters, evaluation and fine-tuning remain cancelled')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--report-interval', type=int, default=300)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, pipeline.terminate)
    signal.signal(signal.SIGINT, pipeline.terminate)
    run = args.run_dir.resolve()
    with (run / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = SingleClusterPipeline(run, concurrency=1, report_interval=args.report_interval)
        try:
            controller.run_pipeline()
        except InterruptedError as error:
            controller.state.update(status='stopped_by_user', message=str(error))
            raise SystemExit(130)
        except Exception as error:
            controller.state.update(status='failed_single_cluster', error=str(error), traceback=traceback.format_exc())
            raise
        finally:
            controller.close_children()
            controller.save()
            controller.report(force=True)


if __name__ == '__main__':
    main()
