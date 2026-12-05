import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'StoikovKV OTel Control Plane — Multi-Node GPU & Inference Observability',
  description:
    'OpenTelemetry dashboard monitoring heterogeneous nodes, GPUs, KV-cache efficiency, SLO goodput, and distributed traces across inference clusters.',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="font-sans antialiased bg-slate-950 text-slate-100">
        {children}
      </body>
    </html>
  );
}
