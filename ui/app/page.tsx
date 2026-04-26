"use client";

import { useState } from "react";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
  useMutation,
} from "@tanstack/react-query";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

const SKILLS = [
  "Active Listening", "Critical Thinking", "Reading Comprehension", "Writing",
  "Speaking", "Mathematics", "Science", "Programming", "SQL", "Statistics",
  "Data Visualization", "Machine Learning", "Project Management", "Negotiation",
  "Persuasion", "Service Orientation", "Coordination", "Time Management",
  "Operations Analysis", "Systems Analysis", "Quality Control Analysis",
  "Equipment Maintenance", "Equipment Selection", "Installation", "Repairing",
  "Troubleshooting", "Complex Problem Solving", "Judgment & Decision Making",
  "Active Learning", "Learning Strategies", "Monitoring", "Social Perceptiveness",
  "Instructing", "Management of Personnel Resources", "Management of Financial Resources",
  "Management of Material Resources", "Technology Design", "Operations Monitoring",
  "Process Engineering", "Risk Assessment",
];

type GapItem = {
  skill: string;
  required: number;
  employee: number;
  gap: number;
  months_to_close: number;
  recommendation: string;
};
type GapResponse = {
  match_score: number;
  target_role: string;
  top_gaps: GapItem[];
  reskill_effort_months: number;
  disclaimer: string;
};

const qc = new QueryClient();

function defaultEmployeeSkills(): Record<string, number> {
  // A demo employee strong in data + comms, weak elsewhere.
  const out: Record<string, number> = {};
  SKILLS.forEach((s) => (out[s] = 2));
  ["SQL", "Statistics", "Critical Thinking", "Writing", "Active Listening"].forEach(
    (s) => (out[s] = 5),
  );
  return out;
}

export default function Page() {
  return (
    <QueryClientProvider client={qc}>
      <Home />
    </QueryClientProvider>
  );
}

function Home() {
  const [target, setTarget] = useState<string>("Data Scientist");
  const [skills, setSkills] = useState<Record<string, number>>(defaultEmployeeSkills());

  const rolesQ = useQuery<{ roles: string[] }>({
    queryKey: ["roles"],
    queryFn: async () => {
      const r = await fetch(`${API}/roles`);
      if (!r.ok) throw new Error("failed");
      return r.json();
    },
  });

  const mutation = useMutation<GapResponse, Error>({
    mutationFn: async () => {
      const r = await fetch(`${API}/gap`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ employee_skills: skills, target_role: target, k: 5 }),
      });
      if (!r.ok) throw new Error("failed");
      return r.json();
    },
  });

  const data = mutation.data;

  return (
    <main className="min-h-screen p-8 max-w-5xl mx-auto">
      <h1 className="text-3xl font-bold">Skill Gap Analysis</h1>
      <p className="opacity-70 mb-6">
        How close is this employee to a target role — and which skills are the highest-leverage gaps?
      </p>

      <div className="flex items-center gap-3 mb-6">
        <label className="text-sm uppercase opacity-60">Target role</label>
        <select
          value={target}
          onChange={(e) => setTarget(e.target.value)}
          className="rounded-xl border px-3 py-2"
        >
          {(rolesQ.data?.roles ?? ["Data Scientist"]).map((r) => (
            <option key={r} value={r}>{r}</option>
          ))}
        </select>
        <button
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending}
          className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
        >
          {mutation.isPending ? "Analysing…" : "Compute gap"}
        </button>
      </div>

      <details className="mb-6">
        <summary className="cursor-pointer text-sm opacity-70">Edit demo employee skills (1-5)</summary>
        <div className="mt-3 grid grid-cols-2 md:grid-cols-3 gap-2">
          {SKILLS.map((s) => (
            <label key={s} className="flex items-center gap-2 text-xs">
              <span className="flex-1 truncate" title={s}>{s}</span>
              <input
                type="number"
                min={1}
                max={5}
                value={skills[s]}
                onChange={(e) => setSkills({ ...skills, [s]: Number(e.target.value) })}
                className="w-14 rounded border px-2 py-1"
              />
            </label>
          ))}
        </div>
      </details>

      {data && (
        <>
          <div className="grid grid-cols-3 gap-4">
            <Stat label="Match score" value={(data.match_score * 100).toFixed(1) + "%"} />
            <Stat label="Top gaps surfaced" value={data.top_gaps.length.toString()} />
            <Stat label="Reskill effort (mo)" value={data.reskill_effort_months.toFixed(1)} />
          </div>

          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-3">Top skill gaps</div>
            <ul className="space-y-3">
              {data.top_gaps.map((g) => (
                <li key={g.skill}>
                  <div className="flex justify-between text-sm">
                    <span className="font-medium">{g.skill}</span>
                    <span className="opacity-70">
                      {g.employee.toFixed(0)} → {g.required.toFixed(0)} (~{g.months_to_close} mo)
                    </span>
                  </div>
                  <div className="mt-1 h-2 bg-gray-100 rounded">
                    <div
                      className="h-2 bg-black rounded"
                      style={{ width: `${(g.employee / 5) * 100}%` }}
                    />
                  </div>
                  <div className="text-xs opacity-70 mt-1">{g.recommendation}</div>
                </li>
              ))}
            </ul>
          </div>

          <p className="mt-6 text-xs opacity-60 italic">{data.disclaimer}</p>
        </>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-2xl font-semibold mt-1">{value}</div>
    </div>
  );
}
