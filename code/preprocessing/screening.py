"""Rules for already harmonized, restricted screening tables. Never reapply to retained releases."""
import numpy as np
from scipy.stats import norm

def sensitivity(hits, signal, false_alarms, noise):
    return norm.ppf((hits+.5)/(signal+1))-norm.ppf((false_alarms+.5)/(noise+1))

def excluded_attention(session_d, cell_d, no_attention, documented_low_completion):
    # Each input series has a participant index, repeated for sessions or cells.
    session_failed = set(session_d[session_d<=.5].index)
    cell_failed = set(cell_d[cell_d<=.5].index)
    return (cell_failed-session_failed) | set(no_attention) | set(documented_low_completion)

def direction_qc(trials, excluded, sessions):
    """Columns id, session, response and target. Pass one session label for load."""
    d=trials.loc[~trials.id.isin(excluded)].dropna(subset=['response']).copy()
    def passing(frame,n):
        counts=frame.groupby(['id','session']).size().unstack(fill_value=0)
        return counts.reindex(columns=sessions,fill_value=0).min(axis=1).loc[lambda s:s>=n].index
    d=d[d.id.isin(passing(d,50))].copy()
    error=(d.response-d.target+180)%360-180
    d=d[np.abs(error-error.mean())<=3*error.std(ddof=1)]
    return d[d.id.isin(passing(d,100))]
