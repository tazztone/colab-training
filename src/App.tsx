import React, { useState } from 'react';
import { Download } from 'lucide-react';
import {
  JobFormState,
  computeSteps,
  createInitialJobState,
  renderMossConfig,
} from './lib/mossConfig';
import { JobConfigurator } from './components/JobConfigurator';
import { DatasetPrepView } from './components/DatasetPrepView';
import { SyncVerifyView } from './components/SyncVerifyView';
import { ColabLaunchView } from './components/ColabLaunchView';

type TabId = 'config' | 'dataset' | 'sync' | 'launch';

const NAV_ITEMS: { id: TabId; label: string }[] = [
  { id: 'config', label: 'Job Config' },
  { id: 'dataset', label: 'Dataset QA' },
  { id: 'sync', label: 'Sync & Verify' },
  { id: 'launch', label: 'Colab Launch' },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>('config');
  const [jobState, setJobState] = useState<JobFormState>(() =>
    createInitialJobState('g4_96g')
  );

  const handleDownloadYaml = () => {
    const { yamlText } = renderMossConfig(jobState);
    const blob = new Blob([yamlText], { type: 'text/yaml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${jobState.runName || 'moss_lokr'}_config.yaml`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSyncImageCount = (count: number) => {
    setJobState((prev) => ({
      ...prev,
      numImages: Math.max(1, count),
      steps: prev.autoSteps ? computeSteps(Math.max(1, count), prev.saveEvery) : prev.steps,
    }));
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-[1280px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setActiveTab('config')}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            MOSS-Image Studio
          </button>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-7 text-sm font-medium">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                    active
                      ? 'text-slate-900 border-slate-900'
                      : 'text-slate-500 border-transparent hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleDownloadYaml}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download YAML
            </button>
          </div>
        </div>

        {/* Mobile Nav Row */}
        <div className="md:hidden border-t border-slate-100 px-4 py-2 flex items-center gap-2 overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 ${
                  active ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="flex-1 max-w-[1280px] w-full mx-auto px-6 py-8">
        {activeTab === 'config' && (
          <JobConfigurator
            state={jobState}
            onChange={setJobState}
            onDownloadYaml={handleDownloadYaml}
          />
        )}
        {activeTab === 'dataset' && (
          <DatasetPrepView
            triggerWord={jobState.triggerWord}
            onSyncImageCount={handleSyncImageCount}
          />
        )}
        {activeTab === 'sync' && <SyncVerifyView />}
        {activeTab === 'launch' && <ColabLaunchView state={jobState} />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-[1280px] mx-auto px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>colab-training · MOSS-Image Character LoKr Harness</span>
          <span>Target: Google Colab G4 (RTX PRO 6000 Blackwell 96 GB) · ostris/ai-toolkit</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
