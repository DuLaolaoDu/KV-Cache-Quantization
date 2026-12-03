"""教师测量矩阵：实验 04–06。每个条件保存逐轮记录和原始 Token。"""

from dataclasses import asdict
from math import isfinite

from .contracts import Observation
from .decode import NeuralDraft, checked_decision, generate, token_ids, verify_rounds
from .inference_lab_tools import qwen_forward
from .lab04_verify import verify_greedy, verify_sample
from .lab05_proposer import HistoryProposer
from .lab06_dynamic import AdaptivePolicy
from .results import checkpoint, progress, strict_int
from .trials import run_trials


def run_case(out, request, variant, target, args, proposer, policy, check, *, verify=None, mode="batch"):
    def one():
        options = {"mode": mode, "factories": True, "topic": getattr(args, "topic", "04–06")}
        if verify is not None:
            options["verify"] = verify
        return generate(target, request["prompt"], args.tokens, proposer, policy, **options)

    def validate(sample):
        if verify is not None:
            verify_rounds(sample)
        check(sample)

    return run_trials(out, request["id"], variant, args.repeats, one, check=validate)


def ensure_equal(expected, actual):
    if len(expected) != len(actual):
        raise ValueError(f"输出长度不一致：{len(expected)} != {len(actual)}")
    for i, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            raise ValueError(f"贪心输出第 {i} 个 Token 不同：参考={a}，实测={b}")


def real_sampling_checks(target, assistant, prompt, seed, *, group=None, request_id=None):
    import torch

    device = target.device
    rng = torch.Generator(device=device).manual_seed(seed)
    group = {"trials": []} if group is None else group
    records = group["trials"]
    q_first = None
    branches = set()
    for i in range(1, 33):
        record = group["current_trial"] = {"repeat": i, "draft": []}
        progress(condition={"id": request_id, "variant": "sampling"}, phase="sampling", repeat=i)
        if q_first is None:
            q_first = qwen_forward(assistant, prompt, logits_to_keep=1).logits[0, -1].float().softmax(-1)
        first = torch.multinomial(q_first, 1, generator=rng).item()
        record["draft"].append(first)
        q_second = qwen_forward(assistant, [*prompt, first], logits_to_keep=1).logits[0, -1].float().softmax(-1)
        draft = [first, torch.multinomial(q_second, 1, generator=rng).item()]
        record["draft"] = draft
        q = torch.stack((q_first, q_second))
        record["q_candidate"] = [q[j, t].item() for j, t in enumerate(draft)]
        p = qwen_forward(target, [*prompt, *draft], logits_to_keep=3).logits[0].float().softmax(-1)
        record["p_candidate"] = [p[j, t].item() for j, t in enumerate(draft)]
        decision = checked_decision(verify_sample(draft.copy(), p.clone(), q.clone(), generator=rng), "04")
        n = decision.accepted
        record.update(output=decision.tokens, accepted=n, rejected_at=decision.rejected_at)
        if not 0 <= n <= 2 or len(decision.tokens) != n + 1 or list(decision.tokens[:n]) != draft[:n]:
            raise ValueError("K=2 概率验证的提交前缀或长度错误")
        last = decision.tokens[-1]
        if n == 2:
            valid = decision.rejected_at is None and 0 <= last < p.shape[1] and p[2, last] > 0
        else:
            valid = (decision.rejected_at == n and p[n, draft[n]] < q[n, draft[n]]
                     and 0 <= last < p.shape[1] and p[n, last] > q[n, last])
        if not valid or any(p[i, draft[i]] == 0 for i in range(n)):
            raise ValueError("K=2 概率验证的拒绝位置、纠正或额外 Token 错误")
        records.append(group.pop("current_trial"))
        checkpoint()
        branches.add(decision.rejected_at is None)
        if len(branches) == 2:
            break
    return records


def sampling_distributions(out):
    """每场仅一次，在 CPU 上分别抽查首个提交和全接受后的额外位置。"""
    import torch

    groups = out["sampling_distributions"] = {}
    for name, seed, forecast, draft_probs in (
        ("first", 42, [[.2, .3, .5], [1., 0., 0.]], [.7, .2, .1]),
        ("bonus", 1729, [[1., 0., 0.], [1/3, 1/3, 1/3]], [1., 0., 0.]),
    ):
        p, q = torch.tensor(forecast), torch.tensor([draft_probs])
        expected = forecast[int(name == "bonus")]
        rng = torch.Generator().manual_seed(seed)
        draws = torch.multinomial(q[0], 3000, replacement=True, generator=rng).tolist()
        counts = [0, 0, 0]
        record = groups[name] = {"seed": seed, "target": expected, "p": forecast, "q": [draft_probs],
                                 "planned": len(draws), "completed": 0, "tolerance": .045,
                                 "counts": counts, "passed": None}
        condition = {"variant": "sampling_distribution", "position": name}
        progress(condition=condition, phase="sampling", repeat=1)
        for trial, token in enumerate(draws, 1):
            try:
                decision = checked_decision(verify_sample([token], p.clone(), q.clone(), generator=rng), "04")
                if (not 0 <= decision.accepted <= 1 or len(decision.tokens) != decision.accepted + 1
                        or name == "bonus" and (decision.accepted != 1 or decision.rejected_at is not None
                                                or decision.tokens[0] != token)):
                    raise ValueError(f"04 {name} 概率试验提交数、首拒位置或前缀不合法")
                chosen = decision.tokens[-1 if name == "bonus" else 0]
                if not 0 <= chosen < len(counts):
                    raise ValueError(f"04 {name} 概率试验返回词表外 ID：{chosen}")
            except (Exception, KeyboardInterrupt):
                progress(condition=condition, phase="sampling", repeat=trial)
                raise
            counts[chosen] += 1
            record['completed'] = trial
            progress(condition=condition, phase="sampling", repeat=trial)
        record['passed'] = max(abs(n / len(draws) - t) for n, t in zip(counts, expected)) <= record['tolerance']
        if not record['passed']:
            progress(condition=condition, phase="distribution_check", repeat=len(draws))
            raise ValueError(f"04 {name} 概率分布超出容差 {record['tolerance']}：{counts}")
        checkpoint()


def fixed(k):
    return lambda: (lambda _history, _observations: k)


def history_control(target, out):
    prompt = [1, 2, 6, 7, 1, 2]
    probe = out["history_control"] = {"prompt": prompt, "expected_first_draft": [6]}
    progress(condition="history_control", phase="validation", repeat=1)
    proposer = HistoryProposer()

    def propose(history, limit):
        draft = token_ids(proposer(history, limit), "05 history_control.draft_ids")
        probe.setdefault("actual_first_draft", draft)
        return draft

    ar = generate(target, prompt, 2, lambda _h, _k: [], fixed(0)())
    sample = generate(target, prompt, 2, propose, fixed(1)())
    probe.update(baseline_ids=ar["output_ids"], output_ids=sample["output_ids"], rounds=sample["rounds"])
    if probe["actual_first_draft"] != [6] or sample["rounds"][0]["proposed"] != 1:
        raise ValueError("历史候选控制请求应在首轮提出 [6]")
    ensure_equal(ar["output_ids"], sample["output_ids"])
    checkpoint()
    progress(condition="longest_match", phase="validation", repeat=1)
    longest = [1, 2, 3, 4, 8, 2, 3, 9, 1, 2, 3]
    got = token_ids(HistoryProposer()(longest.copy(), 1), "05 longest_match.draft_ids")
    out['longest_match'] = {'history': longest, 'expected': [4], 'actual': got}
    if got != [4]:
        raise ValueError('05 最长匹配控制请求应提出 [4]')
    checkpoint()


DEFAULT_FEEDBACK = [
    {"accept_fraction": 1., "draft_ms": .1, "verify_ms": 10.},
    {"accept_fraction": 0., "draft_ms": 10., "verify_ms": .1},
]


def validate_profile(profile):
    if not isinstance(profile, dict) or not all(
        type(profile.get(key)) in {int, float} and isfinite(profile[key]) and profile[key] >= 0
        for key in DEFAULT_FEEDBACK[0]
    ) or profile['accept_fraction'] > 1:
        raise ValueError('06 feedback_probe/feedback_traces 需要 0～1 的 accept_fraction 和非负有限的 draft_ms、verify_ms')


def paired_replay(prompt, output_ids, sequences):
    """两分支沿同一目标 Token 流独立前进；只有同轮且已提交前缀完全相同才比较。"""
    offsets = [0, 0]
    past = [[], []]
    policies = [(AdaptivePolicy(), AdaptivePolicy()) for _ in sequences]
    # 最后一个 profile 之后再观察一次选择，不为该选择制造新的观测。
    for i in range(len(sequences[0]) + 1):
        if any(len(output_ids) - offset <= 1 for offset in offsets):
            break
        choices = []
        for side, (first, repeat) in enumerate(policies):
            history = [*prompt, *output_ids[:offsets[side]]]
            a, b = (strict_int(policy(history.copy(), tuple(past[side])), '06 feedback selected_k')
                    for policy in (first, repeat))
            if a not in (0, 1, 2, 4) or a != b:
                raise ValueError('06 feedback selected_k 非法或同一策略不能重放相同选择')
            choices.append(a)
        if offsets[0] == offsets[1] and choices[0] != choices[1]:
            if past[0] == past[1]:
                raise ValueError('06 相同历史和反馈产生不同 K，请固定策略种子')
            return {'round': i + 1, 'selected_k': choices,
                    'history_ids': [*prompt, *output_ids[:offsets[0]]],
                    'observations': [[asdict(obs) for obs in branch] for branch in past]}
        if i == len(sequences[0]):
            break
        for side, k in enumerate(choices):
            proposed = min(k, len(output_ids) - offsets[side] - 1)
            profile = sequences[side][i]
            accepted = round(proposed * profile['accept_fraction'])
            past[side].append(Observation(k, proposed, accepted, accepted + 1,
                                          profile['draft_ms'], profile['verify_ms']))
            offsets[side] += accepted + 1
    return None


def check_adaptation(request, sample):
    profiles = request.get('feedback_probe', DEFAULT_FEEDBACK)
    if not isinstance(profiles, list) or len(profiles) != 2:
        raise ValueError('06 feedback_probe 需要两组反馈')
    for profile in profiles:
        validate_profile(profile)
    # 两条接受率轨迹互换全收与全拒的顺序，耗时不变；成本对照保持接受率相同。
    high, low = profiles
    n = len(sample['output_ids'])
    def accept_order(fractions):
        pair = [{**high, 'accept_fraction': f} for f in fractions]
        return (pair * n)[:n], (pair[::-1] * n)[:n]

    trials = [('acceptance_order', accept_order((1., 0.)))]
    fractions = high['accept_fraction'], low['accept_fraction']
    if fractions != (1., 0.):
        trials.append(('configured_acceptance_order', accept_order(fractions)))
    for f in (0., 1.):
        trials.append((f'cost_accept_{int(f)}', ([{**high, 'accept_fraction': f}] * n,
                                                [{**low, 'accept_fraction': f}] * n)))
    extras = request.get('feedback_traces', [])
    if not isinstance(extras, list):
        raise TypeError('06 feedback_traces 应是校准阶段预先声明的轨迹列表')
    for i, trace in enumerate(extras):
        if not isinstance(trace, dict) or not all(isinstance(trace.get(key), list) and trace[key]
                                                 for key in ('left', 'right')) or len(trace['left']) != len(trace['right']):
            raise ValueError('06 feedback_traces 两分支须是等长非空的 profile 列表')
        sequences = (trace['left'], trace['right'])
        for seq in sequences:
            for profile in seq:
                validate_profile(profile)
        trials.append((f'calibration_{i + 1}', sequences))

    offset = 0
    selections = []
    for i, row in enumerate(sample['rounds'], 1):
        if n - offset > 1:
            selections.append({'round': i, 'remaining': n - offset, 'selected_k': row['selected_k']})
        offset += row['committed']
    witness = None
    checked = []
    for source, sequences in trials:
        checked.append(source)
        witness = paired_replay(request['prompt'], sample['output_ids'], sequences)
        if witness is not None:
            witness['source'] = source
            break
    return {'switched_in_sample': len({r['selected_k'] for r in selections}) >= 2,
            'selections': selections, 'profiles': profiles, 'probes_run': checked, 'feedback_contrast': witness}


def validate_topic_requests(topic, requests):
    if topic == "05" and not {"repeat", "code", "qa"} <= {r.get("kind") for r in requests}:
        raise ValueError("实验 05 需要 repeat、code 和 qa 三类输入")
    if topic == "06":
        kinds = [r.get("kind") for r in requests]
        if any(not isinstance(k, str) or not k.strip() for k in kinds) or len({k.strip() for k in kinds}) < 2:
            raise ValueError("实验 06 每条请求均需非空 kind，且至少需要两种负载类型")


def decode_matrix(topic, target, assistant, args, requests, out):
    validate_topic_requests(topic, requests)
    if topic == "04":
        sampling_distributions(out)  # 尚无请求 ID 和性能样本，快照很小。
    out["requests"] = requests
    out["sampling_checks"] = []
    grade = {"switch": None, "feedback": None}
    if topic == "06":
        out["grade_evidence"] = grade
    if topic == "05":
        history_control(target, out)

    def empty():
        return lambda _history, _limit: []

    for request in requests:
        prompt = request["prompt"]
        expected = None

        def check(item):
            nonlocal expected
            if expected is None:
                expected = list(item["output_ids"])
            else:
                ensure_equal(expected, item["output_ids"])

        def check_adaptive(item, request=request):
            check(item)
            item["adaptation"] = check_adaptation(request, item)

        run_case(out, request, "autoregressive", target, args, empty, fixed(0), check)

        def neural():
            return NeuralDraft(assistant)

        if topic == "04":
            group = {"id": request["id"], "seed": args.seed, "trials": []}
            out["sampling_checks"].append(group)
            real_sampling_checks(target, assistant, prompt, args.seed, group=group, request_id=request["id"])
            variants = [
                ("serial_verify", neural, fixed(4), verify_greedy, "serial"),
                ("batch_verify", neural, fixed(4), verify_greedy, "batch"),
            ]
        elif topic == "05":
            variants = [
                ("history_proposer", HistoryProposer, fixed(4), None, "batch"),
            ]
        else:
            variants = [
                (f"fixed_k{k}", neural, fixed(k), None, "batch") for k in (1, 2, 4)
            ] + [("adaptive_k", neural, AdaptivePolicy, None, "batch")]
        for name, proposer, policy, verify, mode in variants:
            validate = check_adaptive if name == "adaptive_k" else check
            items = run_case(out, request, name, target, args, proposer, policy, validate, verify=verify, mode=mode)
            if name == "adaptive_k":
                for repeat, item in enumerate(items, 1):
                    evidence = item["adaptation"]
                    where = {"id": request["id"], "variant": name, "repeat": repeat}
                    if grade["switch"] is None and evidence["switched_in_sample"]:
                        grade["switch"] = where
                    if grade["feedback"] is None and evidence["feedback_contrast"] is not None:
                        grade["feedback"] = {**where, "probe": evidence["feedback_contrast"]["source"]}
                checkpoint()
    if topic == "06":
        out['grade_status'] = ('smoke' if args.smoke else 'passed' if all(grade.values()) else
                               'pending_review' if grade['switch'] else 'failed')
        if out['grade_status'] == 'failed':
            raise ValueError("06 正式动态组须在同一次生成中、尚有草稿预算时切换 K")
